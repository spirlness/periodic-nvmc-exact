"""Data-parallel multi-device pmap VMC step and sharded carry initialization."""

import warnings

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax
from jax.flatten_util import ravel_pytree

from .ansatz import ref_log_psi_complex
from .config import (
    CLIP_MODES,
    F32,
    F64,
    MINSR_DAMPING_MODES,
    _const,
    _kfac_orbital_specs,
    _resolve_dot_precision,
    _spec_dtypes,
    _spec_kvecs,
    _spec_lattice,
)
from .ewald import _lattice_tensors
from .mcmc import _check_coupling_guard, _resolve_mcmc_proposal, make_mcmc_fn
from .optimizers import (
    _flatten_batch_tree,
    _kfac_dense_pairs,
    _kfac_single_walker_stats,
    _kfac_solve_update,
    _log_psi_re_im_grads_single,
    ref_clip_and_center_el,
)
from .vmc import _make_fused_local_energy_fn, init_carry


def make_sharded_vmc_step(spec, micro_batch, n_devices=None, coord_block_size=None,
                          scan_dets=False, momentum_beta=0.85, optimizer="minsr",
                          kfac_damping=1e-3, kfac_ema_decay=0.95, kfac_norm_constraint=1e-3,
                          kfac_centered=False, minsr_jac_dtype=None,
                          minsr_damping_mode="isotropic", minsr_iso_damping=1e-3,
                          minsr_spring_mu=0.0, minsr_gram_precision=None,
                          cg_damping=1e-3, cg_iters=20, cg_tol=1e-6, cg_mu=0.0,
                          mcmc_proposal="isotropic", mcmc_aniso_ratio=3.2,
                          mcmc_aniso_rc=None, mcmc_aniso_z_thresh=1.5,
                          clip_mode="l2", max_update_norm=None, fs_norm_constraint=0.10,
                          coupling_guard=True, return_metrics=False,
                          bloch_strategy="auto", donate_carry=False):
    """Exact data-parallel multi-GPU VMC step supporting ``minsr``, ``streaming_kfac``, and ``streaming_cgsr``."""
    if optimizer not in ("minsr", "streaming_kfac", "streaming_cgsr"):
        raise ValueError("make_sharded_vmc_step supports optimizer in ('minsr', 'streaming_kfac', 'streaming_cgsr')")
    if minsr_damping_mode not in MINSR_DAMPING_MODES:
        raise ValueError(f"minsr_damping_mode must be one of {MINSR_DAMPING_MODES}, got {minsr_damping_mode!r}")
    if optimizer == "minsr" and minsr_damping_mode == "lm":
        warnings.warn(
            "minsr_damping_mode='lm' uses sample-diagonal damping which introduces sample-weighting bias; "
            "prefer 'isotropic' (default) or 'adaptive' for unbiased variational updates.",
            RuntimeWarning,
            stacklevel=2,
        )
    if clip_mode not in CLIP_MODES:
        raise ValueError(f"clip_mode must be one of {CLIP_MODES}, got {clip_mode!r}")
    if not (0.0 <= float(minsr_spring_mu) < 1.0):
        raise ValueError(f"minsr_spring_mu must be in [0, 1), got {minsr_spring_mu!r}")
    if not (0.0 <= float(cg_mu) < 1.0):
        raise ValueError(f"cg_mu must be in [0, 1), got {cg_mu!r}")

    n_dev = int(jax.local_device_count() if n_devices is None else n_devices)
    n_e, n_up = int(spec["n_e"]), int(spec["n_up"])
    n_dn = n_e - n_up
    L = _spec_lattice(spec)
    atoms, charges = spec["atoms"], spec.get("charges")
    kvecs_up_arr, kvecs_dn_arr = _spec_kvecs(spec)
    n_twists, n_walkers = int(spec["n_twists"]), int(spec["n_walkers"])
    tdt, pdt = _spec_dtypes(spec)

    if minsr_jac_dtype is None:
        jdt = pdt
    elif isinstance(minsr_jac_dtype, str):
        jdt = F32 if minsr_jac_dtype.strip().lower() in ("float32", "fp32", "f32") else F64
    else:
        jdt = jnp.dtype(minsr_jac_dtype)
    gram_prec = _resolve_dot_precision(minsr_gram_precision)

    if n_walkers % n_dev != 0:
        raise ValueError(f"n_walkers={n_walkers} must be divisible by n_devices={n_dev}")
    n_loc_per_tw = n_walkers // n_dev
    n_loc_total = n_twists * n_loc_per_tw
    n_w = n_twists * n_walkers

    m = min(int(micro_batch), n_loc_total)
    if n_loc_total % m != 0:
        for cand in range(m, 0, -1):
            if n_loc_total % cand == 0:
                m = cand
                break
    n_chunks = n_loc_total // m

    resolved_prop, _, _, _ = _resolve_mcmc_proposal(
        mcmc_proposal, atoms, charges=charges,
        aniso_z_thresh=mcmc_aniso_z_thresh, aniso_rc=mcmc_aniso_rc,
    )
    _check_coupling_guard(
        atoms, charges, optimizer, resolved_prop,
        spring_epochs=1, n_chunks=n_chunks, coupling_guard=coupling_guard,
    )
    use_aniso_clamp = (resolved_prop == "core_valence_aniso") and (float(mcmc_aniso_ratio) != 1.0)
    if use_aniso_clamp:
        _, L_inv_sh, _, _, _ = _lattice_tensors(L, pdt)
        h_min_sh = float(1.0 / np.max(np.linalg.norm(np.asarray(L_inv_sh, dtype=np.float64), axis=-1)))
        ss_max_sh = _const(max(1e-3, 0.25 * h_min_sh / float(mcmc_aniso_ratio)), pdt)
        ss_min_sh = _const(1e-4, pdt)

    l2_cap = (0.80 if clip_mode == "l2" else 10.0) if max_update_norm is None else float(max_update_norm)

    kfac_n_loc = {}
    for wk, _ in _kfac_dense_pairs(spec["params"]):
        kfac_n_loc[wk] = float(n_e * n_e) if wk.startswith("w2") else float(n_e)
    for ok, n_sig in _kfac_orbital_specs(n_up, n_dn):
        kfac_n_loc[ok] = float(n_sig)

    mcmc_twist_loc = make_mcmc_fn(
        lambda p, rr, kv: ref_log_psi_complex(
            p, rr, kv[0], kv[1], L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        L, n_loc_per_tw, int(spec["mcmc_steps"]), dtype=pdt, micro_batch=m,
        proposal=mcmc_proposal, atoms=atoms, charges=charges,
        aniso_ratio=mcmc_aniso_ratio, aniso_rc=mcmc_aniso_rc,
        aniso_z_thresh=mcmc_aniso_z_thresh, adapt_step_size=False,
    )
    ring_perm = [(i, (i + 1) % n_dev) for i in range(n_dev)]
    el_one_fused = _make_fused_local_energy_fn(
        spec, coord_block_size=coord_block_size, scan_dets=scan_dets,
        bloch_strategy=bloch_strategy,
    )

    def sharded_step(carry, lr_val):
        p, opt_state, w_loc, ss_all, rng_k = carry
        lr_p = jnp.asarray(lr_val, dtype=pdt)
        dev_idx = lax.axis_index("dev")

        rng_k, k_mc = jax.random.split(rng_k)
        w_loc, _, acc_loc = jax.vmap(lambda rw, kv, ss, kk: mcmc_twist_loc(p, rw, kv, ss, kk))(
            w_loc, (kvecs_up_arr, kvecs_dn_arr), ss_all, jax.random.split(k_mc, n_twists)
        )
        mean_acc = lax.pmean(acc_loc, "dev") if n_dev > 1 else acc_loc
        ss_next = jnp.where(mean_acc > 0.55, ss_all * 1.02, jnp.where(mean_acc < 0.45, ss_all * 0.98, ss_all))
        if use_aniso_clamp:
            ss_next = jnp.clip(ss_next, ss_min_sh, ss_max_sh)

        r_flat = w_loc.reshape(n_loc_total, n_e, 3)
        ku_flat = jnp.repeat(kvecs_up_arr, n_loc_per_tw, axis=0)
        kd_flat = jnp.repeat(kvecs_dn_arr, n_loc_per_tw, axis=0)
        r_chunks = r_flat.reshape(n_chunks, m, n_e, 3)
        ku_chunks = ku_flat.reshape(n_chunks, m, kvecs_up_arr.shape[1], 3)
        kd_chunks = kd_flat.reshape(n_chunks, m, kvecs_dn_arr.shape[1], 3)

        def el_chunk(pp, rc, kuc, kdc):
            return jax.vmap(lambda r_i, ku_i, kd_i: el_one_fused(pp, r_i, ku_i, kd_i))(rc, kuc, kdc)

        _, el_chunks = lax.scan(
            lambda _, inp: (None, el_chunk(p, inp[0], inp[1], inp[2])),
            None, (r_chunks, ku_chunks, kd_chunks),
        )
        el_loc = lax.stop_gradient(el_chunks.reshape(n_twists, n_loc_per_tw))

        if n_dev > 1:
            el_all_dev = lax.all_gather(el_loc, "dev", axis=0)
            el_global = el_all_dev.transpose(1, 0, 2).reshape(n_twists, n_walkers)
            d_global = jax.vmap(ref_clip_and_center_el)(el_global)
            d_by_dev = d_global.reshape(n_twists, n_dev, n_loc_per_tw).transpose(1, 0, 2)
            d_loc = d_by_dev[dev_idx]
        else:
            el_global = el_loc
            d_loc = jax.vmap(ref_clip_and_center_el)(el_loc)

        inv_nw = _const(1.0 / n_w, pdt)

        def _apply_trust_region_sh(dp_flat_in, dp_fs_in):
            dp_l2 = jnp.linalg.norm(dp_flat_in)
            scale_l2 = jnp.minimum(_const(1.0, pdt), _const(l2_cap, pdt) / (dp_l2 + _const(1e-8, pdt)))
            if clip_mode == "fubini_study":
                scale_fs = jnp.minimum(
                    _const(1.0, pdt),
                    _const(fs_norm_constraint, pdt) / (jnp.abs(lr_p) * dp_fs_in + _const(1e-12, pdt)),
                )
                scale = jnp.minimum(scale_fs, scale_l2)
            else:
                scale = scale_l2
            return dp_flat_in * scale, dp_l2, dp_fs_in, scale

        if optimizer == "minsr":
            p_flat_ref, unflatten_p = ravel_pytree(p)
            n_params_flat = p_flat_ref.shape[0]

            mb_tw = min(m, n_loc_per_tw)
            while n_loc_per_tw % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_loc_per_tw // mb_tw
            inv_loc_w = _const(1.0 / n_loc_per_tw, pdt)

            def mean_grad_tw_loc(_, inp_tw):
                r_tw, ku_tw, kd_tw = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)

                def eval_sum_mb(q, r_mb):
                    lps = jax.vmap(
                        lambda rr: ref_log_psi_complex(
                            q, rr, ku_tw, kd_tw, L, n_up, atoms=atoms, charges=charges,
                            trunk_dtype=tdt, phys_dtype=pdt,
                        )
                    )(r_mb)
                    return jnp.sum(jnp.real(lps).astype(pdt)), jnp.sum(jnp.imag(lps).astype(pdt))

                def acc_mb(acc, r_mb):
                    sr, si = acc
                    _, vjp_fn = jax.vjp(lambda q: eval_sum_mb(q, r_mb), p)
                    gr = ravel_pytree(vjp_fn((_const(1.0, pdt), _const(0.0, pdt)))[0])[0].astype(pdt)
                    gi = ravel_pytree(vjp_fn((_const(0.0, pdt), _const(1.0, pdt)))[0])[0].astype(pdt)
                    return (sr + gr, si + gi), None

                z_p = jnp.zeros((n_params_flat,), dtype=pdt)
                (sum_r, sum_i), _ = lax.scan(acc_mb, (z_p, z_p), rc_tw)
                return None, (sum_r * inv_loc_w, sum_i * inv_loc_w)

            _, (mu_re_tw, mu_im_tw) = lax.scan(mean_grad_tw_loc, None, (w_loc, kvecs_up_arr, kvecs_dn_arr))
            if n_dev > 1:
                mu_re_tw = lax.pmean(mu_re_tw, "dev")
                mu_im_tw = lax.pmean(mu_im_tw, "dev")

            tw_idx_loc = jnp.repeat(jnp.arange(n_twists), n_loc_per_tw)
            tw_chunks_loc = tw_idx_loc.reshape(n_chunks, m)

            def grad_chunk_loc(_, inp):
                rc, kuc, kdc, tc = inp
                g_re, g_im = jax.vmap(
                    lambda rr, ku, kd: _log_psi_re_im_grads_single(
                        p, rr, ku, L, n_up, atoms, tdt, pdt, charges=charges, kv_d=kd
                    )
                )(rc, kuc, kdc)
                u_re = (_flatten_batch_tree(g_re).astype(pdt) - mu_re_tw[tc]).astype(jdt)
                u_im = (_flatten_batch_tree(g_im).astype(pdt) - mu_im_tw[tc]).astype(jdt)
                return None, jnp.concatenate([u_re, u_im], axis=0)

            _, U_chunks = lax.scan(grad_chunk_loc, None, (r_chunks, ku_chunks, kd_chunks, tw_chunks_loc))
            B_loc = 2 * n_loc_total
            U_loc = U_chunks.reshape(B_loc, n_params_flat)

            d_loc_chunks = d_loc.reshape(n_chunks, m)
            rhs_loc = jnp.concatenate([
                _const(2.0, pdt) * jnp.real(d_loc_chunks),
                _const(2.0, pdt) * jnp.imag(d_loc_chunks),
            ], axis=1).reshape(B_loc)

            if n_dev == 1:
                T_mat = inv_nw * lax.dot_general(
                    U_loc, U_loc, (((1,), (1,)), ((), ())), precision=gram_prec
                ).astype(pdt)
                rhs_g = rhs_loc
            else:
                T_row_blocks = jnp.zeros((n_dev, B_loc, B_loc), dtype=pdt)
                U_buf = U_loc
                for step_s in range(n_dev):
                    src_dev = (dev_idx - step_s) % n_dev
                    blk = inv_nw * lax.dot_general(
                        U_loc, U_buf, (((1,), (1,)), ((), ())), precision=gram_prec
                    ).astype(pdt)
                    T_row_blocks = T_row_blocks.at[src_dev].set(blk)
                    if step_s < n_dev - 1:
                        U_buf = lax.ppermute(U_buf, "dev", ring_perm)
                T_row_slab = T_row_blocks.transpose(1, 0, 2).reshape(B_loc, n_dev * B_loc)
                T_mat = lax.all_gather(T_row_slab, "dev", axis=0).reshape(n_dev * B_loc, n_dev * B_loc)
                rhs_g = lax.all_gather(rhs_loc, "dev", axis=0).reshape(n_dev * B_loc)

            diag_idx = jnp.arange(n_dev * B_loc)
            if minsr_damping_mode == "isotropic":
                reg_vec = jnp.full((n_dev * B_loc,), _const(minsr_iso_damping, pdt), dtype=pdt)
            elif minsr_damping_mode == "adaptive":
                lam_adapt = _const(1e-3, pdt) * jnp.mean(T_mat[diag_idx, diag_idx]) + _const(minsr_iso_damping, pdt)
                reg_vec = jnp.full((n_dev * B_loc,), lam_adapt, dtype=pdt)
            else:  # legacy sample-diagonal "lm"
                reg_vec = _const(1e-3, pdt) * T_mat[diag_idx, diag_idx] + _const(1e-4, pdt)
            T_reg = T_mat.at[diag_idx, diag_idx].add(reg_vec)

            if float(minsr_spring_mu) > 0.0:
                prev_dp_flat, unflatten = ravel_pytree(opt_state)
                dp_prior = _const(float(minsr_spring_mu), pdt) * prev_dp_flat.astype(pdt)
                u_prior_loc = lax.dot_general(U_loc, dp_prior.astype(jdt), (((1,), (0,)), ((), ()))).astype(pdt)
                u_prior_g = (
                    u_prior_loc if n_dev == 1
                    else lax.all_gather(u_prior_loc, "dev", axis=0).reshape(n_dev * B_loc)
                )
                v_coeff = jax.scipy.linalg.solve(T_reg, rhs_g - u_prior_g, assume_a="pos")
                if n_dev == 1:
                    dp_corr = inv_nw * lax.dot_general(
                        U_loc, v_coeff.astype(jdt), (((0,), (0,)), ((), ()))
                    ).astype(pdt)
                else:
                    v_loc = lax.dynamic_slice_in_dim(v_coeff, dev_idx * B_loc, B_loc, axis=0)
                    dp_corr = lax.psum(
                        inv_nw * lax.dot_general(
                            U_loc, v_loc.astype(jdt), (((0,), (0,)), ((), ()))
                        ).astype(pdt),
                        "dev",
                    )
                dp_flat = dp_prior + dp_corr
                if clip_mode == "fubini_study" or return_metrics:
                    O_dp = u_prior_g + (T_mat @ v_coeff)
                    dp_fs_raw = jnp.sqrt(jnp.maximum(inv_nw * jnp.dot(O_dp, O_dp), _const(0.0, pdt)))
                else:
                    dp_fs_raw = _const(0.0, pdt)
                dp_flat, dp_l2_raw, dp_fs_raw, clip_scale = _apply_trust_region_sh(dp_flat, dp_fs_raw)
                dp = unflatten(dp_flat)
                new_opt = dp
                p = jax.tree_util.tree_map(lambda param, d: param - lr_p * d, p, dp)
            else:
                v_coeff = jax.scipy.linalg.solve(T_reg, rhs_g, assume_a="pos")
                if n_dev == 1:
                    dp_flat = inv_nw * lax.dot_general(
                        U_loc, v_coeff.astype(jdt), (((0,), (0,)), ((), ()))
                    ).astype(pdt)
                else:
                    v_loc = lax.dynamic_slice_in_dim(v_coeff, dev_idx * B_loc, B_loc, axis=0)
                    dp_flat = lax.psum(
                        inv_nw * lax.dot_general(
                            U_loc, v_loc.astype(jdt), (((0,), (0,)), ((), ()))
                        ).astype(pdt),
                        "dev",
                    )

                if clip_mode == "fubini_study" or return_metrics:
                    Tv = T_mat @ v_coeff
                    dp_fs_raw = jnp.sqrt(jnp.maximum(inv_nw * jnp.dot(Tv, Tv), _const(0.0, pdt)))
                else:
                    dp_fs_raw = _const(0.0, pdt)
                dp_flat, dp_l2_raw, dp_fs_raw, clip_scale = _apply_trust_region_sh(dp_flat, dp_fs_raw)
                dp = unflatten_p(dp_flat)
                beta = _const(momentum_beta, pdt)
                new_opt = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state, dp)
                p = jax.tree_util.tree_map(lambda param, v: param - v, p, new_opt)

        elif optimizer == "streaming_cgsr":
            tw_idx_loc = jnp.repeat(jnp.arange(n_twists), n_loc_per_tw)
            tw_chunks_loc = tw_idx_loc.reshape(n_chunks, m)
            p_flat_ref, unflatten = ravel_pytree(p)

            mb_tw = min(m, n_loc_per_tw)
            while n_loc_per_tw % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_loc_per_tw // mb_tw
            inv_loc_w = _const(1.0 / n_loc_per_tw, pdt)

            def mean_and_var_tw_loc(inp_tw):
                r_tw, ku_tw, kd_tw, d_tw_i = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)
                dc_tw = d_tw_i.reshape(n_loc_c, mb_tw)

                def eval_mb(q, r_mb):
                    lps = jax.vmap(
                        lambda rr: ref_log_psi_complex(
                            q, rr, ku_tw, kd_tw, L, n_up, atoms=atoms, charges=charges,
                            trunk_dtype=tdt, phys_dtype=pdt,
                        )
                    )(r_mb)
                    return jnp.real(lps).astype(pdt), jnp.imag(lps).astype(pdt)

                def acc_mb(acc, inp):
                    sre, sim, gvar = acc
                    r_mb, d_mb = inp
                    _, vjp_fn = jax.vjp(lambda q: eval_mb(q, r_mb), p)
                    ones_m = jnp.ones((mb_tw,), dtype=pdt)
                    zeros_m = jnp.zeros((mb_tw,), dtype=pdt)
                    (gr,) = vjp_fn((ones_m, zeros_m))
                    (gi,) = vjp_fn((zeros_m, ones_m))
                    w_re = _const(2.0, pdt) * jnp.real(d_mb).astype(pdt)
                    w_im = _const(2.0, pdt) * jnp.imag(d_mb).astype(pdt)
                    (gv,) = vjp_fn((w_re, w_im))
                    return (
                        jax.tree_util.tree_map(lambda a, b: a + b.astype(pdt), sre, gr),
                        jax.tree_util.tree_map(lambda a, b: a + b.astype(pdt), sim, gi),
                        jax.tree_util.tree_map(lambda a, b: a + b.astype(pdt), gvar, gv),
                    ), None

                z0 = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p)
                (sre, sim, gvar), _ = lax.scan(acc_mb, (z0, z0, z0), (rc_tw, dc_tw))
                mre_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc_w, sre))
                mim_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc_w, sim))
                gv_raw_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc_w, gvar))
                dre_loc = _const(2.0, pdt) * jnp.mean(jnp.real(d_tw_i).astype(pdt))
                dim_loc = _const(2.0, pdt) * jnp.mean(jnp.imag(d_tw_i).astype(pdt))
                return (
                    mre_flat.astype(pdt), mim_flat.astype(pdt),
                    gv_raw_flat.astype(pdt), dre_loc, dim_loc,
                )

            mu_re_tw, mu_im_tw, gv_raw_tw, dre_tw, dim_tw = lax.map(
                mean_and_var_tw_loc, (w_loc, kvecs_up_arr, kvecs_dn_arr, d_loc)
            )
            if n_dev > 1:
                mu_re_tw = lax.pmean(mu_re_tw, "dev")
                mu_im_tw = lax.pmean(mu_im_tw, "dev")
                gv_raw_tw = lax.pmean(gv_raw_tw, "dev")
                dre_tw = lax.pmean(dre_tw, "dev")
                dim_tw = lax.pmean(dim_tw, "dev")
            gv_tw = gv_raw_tw - dre_tw[:, None] * mu_re_tw - dim_tw[:, None] * mu_im_tw
            rhs_g = jnp.mean(gv_tw, axis=0)
            lam_cg = _const(cg_damping, pdt)

            def fs_matvec(v_flat):
                v_tree = unflatten(v_flat)
                mu_re_dot_v = mu_re_tw @ v_flat
                mu_im_dot_v = mu_im_tw @ v_flat

                def mv_chunk(acc, inp):
                    out_tree, q_re_sum, q_im_sum = acc
                    rc, kuc, kdc, twc = inp

                    def f_mb(q):
                        lps = jax.vmap(
                            lambda rr, ku, kd: ref_log_psi_complex(
                                q, rr, ku, kd, L, n_up, atoms=atoms, charges=charges,
                                trunk_dtype=tdt, phys_dtype=pdt,
                            )
                        )(rc, kuc, kdc)
                        return jnp.real(lps).astype(pdt), jnp.imag(lps).astype(pdt)

                    _, f_lin = jax.linearize(f_mb, p)
                    q_re, q_im = f_lin(v_tree)
                    qt_re = q_re - mu_re_dot_v[twc]
                    qt_im = q_im - mu_im_dot_v[twc]
                    (g_mb,) = jax.linear_transpose(f_lin, p)((qt_re, qt_im))
                    out_tree = jax.tree_util.tree_map(lambda a, b: a + b.astype(pdt), out_tree, g_mb)
                    q_re_sum = q_re_sum.at[twc].add(qt_re)
                    q_im_sum = q_im_sum.at[twc].add(qt_im)
                    return (out_tree, q_re_sum, q_im_sum), None

                z_tree = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p)
                z_tw = jnp.zeros((n_twists,), dtype=pdt)
                (sum_tree, qre_tw, qim_tw), _ = lax.scan(
                    mv_chunk, (z_tree, z_tw, z_tw), (r_chunks, ku_chunks, kd_chunks, tw_chunks_loc)
                )
                sum_flat, _ = ravel_pytree(sum_tree)
                corr_flat = (qre_tw @ mu_re_tw) + (qim_tw @ mu_im_tw)
                local_vec = sum_flat.astype(pdt) - corr_flat
                global_vec = lax.psum(local_vec, "dev") if n_dev > 1 else local_vec
                return inv_nw * global_vec + lam_cg * v_flat

            prev_dp_flat, _ = ravel_pytree(opt_state["vel"])
            has_cg_mu = float(cg_mu) > 0.0
            x0 = _const(cg_mu, pdt) * prev_dp_flat.astype(pdt)
            b_rhs = (rhs_g + lam_cg * x0) if has_cg_mu else rhs_g
            r0 = (b_rhs - fs_matvec(x0)) if has_cg_mu else rhs_g
            p0 = r0
            rs0 = jnp.dot(r0, r0)
            tol_sq = _const(cg_tol ** 2, pdt) * jnp.maximum(jnp.dot(b_rhs, b_rhs), _const(1e-24, pdt))

            def cg_body(state, _):
                x_c, r_c, p_c, rs_c = state
                active = rs_c > tol_sq
                Ap = lax.cond(active, fs_matvec, lambda v: jnp.zeros_like(v), p_c)
                pAp = jnp.maximum(jnp.dot(p_c, Ap), _const(1e-30, pdt))
                alpha = jnp.where(active, rs_c / pAp, _const(0.0, pdt))
                x_n = x_c + alpha * p_c
                r_n = r_c - alpha * Ap
                rs_n = jnp.dot(r_n, r_n)
                beta_cg = jnp.where(active, rs_n / jnp.maximum(rs_c, _const(1e-30, pdt)), _const(0.0, pdt))
                p_n = jnp.where(active, r_n + beta_cg * p_c, p_c)
                return (x_n, r_n, p_n, rs_n), None

            (dp_flat, r_final, _, _), _ = lax.scan(cg_body, (x0, r0, p0, rs0), None, length=int(cg_iters))
            if clip_mode == "fubini_study" or return_metrics:
                fs_sq = jnp.dot(dp_flat, b_rhs - r_final) - lam_cg * jnp.dot(dp_flat, dp_flat)
                dp_fs_raw = jnp.sqrt(jnp.maximum(fs_sq, _const(0.0, pdt)))
            else:
                dp_fs_raw = _const(0.0, pdt)
            dp_flat, dp_l2_raw, dp_fs_raw, clip_scale = _apply_trust_region_sh(dp_flat, dp_fs_raw)
            dp = unflatten(dp_flat)
            if has_cg_mu:
                p = jax.tree_util.tree_map(lambda param, d: param - lr_p * d, p, dp)
                new_opt = {"vel": dp, "step": opt_state["step"] + jnp.int32(1)}
            else:
                beta = _const(momentum_beta, pdt)
                vel = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state["vel"], dp)
                p = jax.tree_util.tree_map(lambda param, v: param - v, p, vel)
                new_opt = {"vel": vel, "step": opt_state["step"] + jnp.int32(1)}

        else:  # optimizer == "streaming_kfac"
            mb_tw = min(m, n_loc_per_tw)
            while n_loc_per_tw % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_loc_per_tw // mb_tw
            inv_loc_w = _const(1.0 / n_loc_per_tw, pdt)
            inv_ntw = _const(1.0 / n_twists, pdt)

            def kfac_twist_loc(tw_acc, inp_tw):
                g_tw_acc, A_tw_acc, G_tw_acc, F_tw_acc = tw_acc
                r_tw, ku_tw, kd_tw, d_tw_i = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)
                dc_tw = d_tw_i.reshape(n_loc_c, mb_tw)
                kuc_mb = jnp.broadcast_to(ku_tw[None, :, :], (mb_tw, ku_tw.shape[0], 3))
                kdc_mb = jnp.broadcast_to(kd_tw[None, :, :], (mb_tw, kd_tw.shape[0], 3))

                def kfac_chunk(acc, inp):
                    g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc = acc
                    rc, dc = inp
                    gv, gr, gi, fsq, Aw, Gw, gzr_w, gzi_w = jax.vmap(
                        lambda rr, ku, kd, de: _kfac_single_walker_stats(
                            p, rr, ku, de, L, n_e, n_up, atoms, charges, tdt, pdt, kv_d=kd
                        )
                    )(rc, kuc_mb, kdc_mb, dc)
                    sum0 = lambda x: jnp.sum(x, axis=0)
                    g_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), g_acc, gv)
                    gr_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), gr_acc, gr)
                    gi_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), gi_acc, gi)
                    f_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), f_acc, fsq)
                    A_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), A_acc, Aw)
                    G_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), G_acc, Gw)
                    gzr_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), gzr_acc, gzr_w)
                    gzi_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), gzi_acc, gzi_w)
                    return (g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc), None

                gz_zero = {k: jnp.zeros(v.shape[:-1], dtype=pdt) for k, v in opt_state["G"].items()}
                init_acc = (
                    jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p),
                    jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p),
                    jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p),
                    jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p),
                    jax.tree_util.tree_map(jnp.zeros_like, opt_state["A"]),
                    jax.tree_util.tree_map(jnp.zeros_like, opt_state["G"]),
                    gz_zero,
                    jax.tree_util.tree_map(jnp.zeros_like, gz_zero),
                )
                (g_sum, gr_sum, gi_sum, f_sum, A_sum, G_sum, gzr_sum, gzi_sum), _ = lax.scan(
                    kfac_chunk, init_acc, (rc_tw, dc_tw)
                )
                g_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, g_sum)
                mu_re_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, gr_sum)
                mu_im_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, gi_sum)
                fsq_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, f_sum)
                A_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, A_sum)
                G_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, G_sum)
                gzr_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, gzr_sum)
                gzi_loc = jax.tree_util.tree_map(lambda x: x * inv_loc_w, gzi_sum)

                if n_dev > 1:
                    g_t = lax.pmean(g_loc, "dev")
                    mu_re_t = lax.pmean(mu_re_loc, "dev")
                    mu_im_t = lax.pmean(mu_im_loc, "dev")
                    fsq_t = lax.pmean(fsq_loc, "dev")
                    A_t = lax.pmean(A_loc, "dev")
                    G_t = lax.pmean(G_loc, "dev")
                    gzr_t = lax.pmean(gzr_loc, "dev")
                    gzi_t = lax.pmean(gzi_loc, "dev")
                else:
                    g_t, mu_re_t, mu_im_t, fsq_t, A_t, G_t, gzr_t, gzi_t = (
                        g_loc, mu_re_loc, mu_im_loc, fsq_loc, A_loc, G_loc, gzr_loc, gzi_loc
                    )

                if kfac_centered:
                    G_centered = {}
                    for k in G_t.keys():
                        n_loc_k = _const(kfac_n_loc[k], pdt)
                        mr_k, mi_k = gzr_t[k], gzi_t[k]
                        if mr_k.ndim == 1:
                            corr = n_loc_k * (jnp.outer(mr_k, mr_k) + jnp.outer(mi_k, mi_k))
                        else:
                            corr = n_loc_k * (
                                jnp.einsum("ki,kj->kij", mr_k, mr_k)
                                + jnp.einsum("ki,kj->kij", mi_k, mi_k)
                            )
                        G_centered[k] = G_t[k] - corr
                    G_t = G_centered

                F_t = jax.tree_util.tree_map(
                    lambda fs, mr, mi: jnp.maximum(fs - mr ** 2 - mi ** 2, _const(0.0, pdt)),
                    fsq_t, mu_re_t, mu_im_t,
                )
                return (
                    jax.tree_util.tree_map(lambda a, b: a + b, g_tw_acc, g_t),
                    jax.tree_util.tree_map(lambda a, b: a + b, A_tw_acc, A_t),
                    jax.tree_util.tree_map(lambda a, b: a + b, G_tw_acc, G_t),
                    jax.tree_util.tree_map(lambda a, b: a + b, F_tw_acc, F_t),
                ), None

            init_tw_acc = (
                jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p),
                jax.tree_util.tree_map(jnp.zeros_like, opt_state["A"]),
                jax.tree_util.tree_map(jnp.zeros_like, opt_state["G"]),
                jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p),
            )
            (g_tw_sum, A_tw_sum, G_tw_sum, F_tw_sum), _ = lax.scan(
                kfac_twist_loc, init_tw_acc, (w_loc, kvecs_up_arr, kvecs_dn_arr, d_loc)
            )
            grad_mean = jax.tree_util.tree_map(lambda x: x * inv_ntw, g_tw_sum)
            A_cur = jax.tree_util.tree_map(lambda x: x * inv_ntw, A_tw_sum)
            G_cur = jax.tree_util.tree_map(lambda x: x * inv_ntw, G_tw_sum)
            F_diag_cur = jax.tree_util.tree_map(lambda x: x * inv_ntw, F_tw_sum)

            dp, new_opt, tr_scale, sq_norm_k = _kfac_solve_update(
                p, grad_mean, A_cur, G_cur, F_diag_cur, opt_state,
                damping=kfac_damping, cov_ema_decay=kfac_ema_decay,
                norm_constraint=kfac_norm_constraint, lr=lr_p, phys_dtype=pdt,
            )
            if max_update_norm is not None or return_metrics:
                dp_flat_k, unflatten_k = ravel_pytree(dp)
                dp_l2_post = jnp.linalg.norm(dp_flat_k)
                dp_l2_raw = dp_l2_post / jnp.maximum(tr_scale, _const(1e-12, pdt))
                if max_update_norm is not None:
                    l2_s = jnp.minimum(_const(1.0, pdt), _const(l2_cap, pdt) / (dp_l2_post + _const(1e-8, pdt)))
                    dp = unflatten_k(dp_flat_k * l2_s)
                    clip_scale = tr_scale * l2_s
                else:
                    clip_scale = tr_scale
                dp_fs_raw = jnp.sqrt(jnp.maximum(sq_norm_k, _const(0.0, pdt)))
            beta = _const(momentum_beta, pdt)
            vel = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state["vel"], dp)
            new_opt["vel"] = vel
            p = jax.tree_util.tree_map(lambda param, v: param - v, p, vel)

        el_re = jnp.real(el_global).astype(pdt)
        e_mean = jnp.mean(el_re) / _const(n_e, pdt)
        v_mean = jnp.var(el_re) / _const(n_e, pdt)
        if return_metrics:
            metrics = {
                "acc_mean": jnp.mean(mean_acc),
                "ss_mean": jnp.mean(ss_next),
                "dp_l2_norm": dp_l2_raw,
                "dp_fs_norm": dp_fs_raw,
                "clip_scale": clip_scale,
                "was_clipped": (clip_scale < _const(0.999999, pdt)).astype(pdt),
            }
            return (p, new_opt, w_loc, ss_next, rng_k), (e_mean, v_mean, metrics)
        return (p, new_opt, w_loc, ss_next, rng_k), (e_mean, v_mean)

    return (
        jax.pmap(sharded_step, axis_name="dev", in_axes=(0, None), donate_argnums=(0,))
        if donate_carry
        else jax.pmap(sharded_step, axis_name="dev", in_axes=(0, None))
    )


def init_sharded_carry(spec, n_devices=None, step_size=0.50, optimizer="minsr"):
    """Initialize replicated params/opt_state/step-size and walker-sharded carry for pmap."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devs = jax.local_devices()
    n_dev = int(len(devs) if n_devices is None else n_devices)
    devs = devs[:n_dev]
    n_twists, n_walkers = int(spec["n_twists"]), int(spec["n_walkers"])
    n_e = int(spec["n_e"])
    if n_walkers % n_dev != 0:
        raise ValueError(f"n_walkers={n_walkers} not divisible by n_devices={n_dev}")
    n_loc = n_walkers // n_dev
    p, opt_state, w_all, ss, rng_k = init_carry(spec, step_size=step_size, optimizer=optimizer)

    rep = lambda x: jnp.broadcast_to(x, (n_dev,) + x.shape)
    p_rep = jax.tree_util.tree_map(rep, p)
    opt_rep = jax.tree_util.tree_map(rep, opt_state)
    ss_rep = rep(ss)
    w_sharded = w_all.reshape(n_twists, n_dev, n_loc, n_e, 3).transpose(1, 0, 2, 3, 4)
    keys = jax.random.split(rng_k, n_dev)
    carry = (p_rep, opt_rep, w_sharded, ss_rep, keys)

    mesh = Mesh(np.array(devs), ("dev",))
    sharding = NamedSharding(mesh, P("dev"))
    return jax.tree_util.tree_map(lambda x: jax.device_put(x, sharding), carry)
