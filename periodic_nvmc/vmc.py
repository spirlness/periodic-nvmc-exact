"""Core VMC execution factories: fused local energy, operator step, VMC step, and burn-in."""

import math
import warnings

import jax
import jax.numpy as jnp
from jax import lax
from jax.flatten_util import ravel_pytree

from .ansatz import _periodic_metric_base, _periodic_metric_base_ee_sym, ref_log_psi_complex
from .config import (
    CLIP_MODES,
    F32,
    F64,
    MINSR_DAMPING_MODES,
    OPTIMIZERS,
    _const,
    _eps_for_dtype,
    _kfac_orbital_specs,
    _resolve_dot_precision,
    _spec_dtypes,
    _spec_kvecs,
    _spec_lattice,
)
from .ewald import _lattice_tensors
from .forward_laplacian import analytical_ke
from .mcmc import _check_coupling_guard, _resolve_mcmc_proposal, make_mcmc_fn
from .optimizers import (
    _flatten_batch_tree,
    _kfac_dense_pairs,
    _kfac_init_state,
    _kfac_single_walker_stats,
    _kfac_solve_update,
    _log_psi_re_im_grads_single,
    ref_clip_and_center_el,
)


def _unpack_kv_pair(kv_u, kv_d=None):
    if kv_d is not None:
        return kv_u, kv_d
    if isinstance(kv_u, tuple) and len(kv_u) == 2:
        return kv_u[0], kv_u[1]
    return kv_u, kv_u


def _make_fused_local_energy_fn(spec, coord_block_size=None, scan_dets=False, bloch_strategy="auto"):
    """Build a fused single-walker E_L = T + V reusing periodic geometry and hoisted static Ewald terms."""
    n_e = int(spec["n_e"])
    n_up = int(spec["n_up"])
    L = _spec_lattice(spec)
    atoms, charges, ew = spec["atoms"], spec.get("charges"), spec["ewald"]
    tdt, pdt = _spec_dtypes(spec)

    L_p = jnp.asarray(L, dtype=pdt)
    lat_pre = _lattice_tensors(L_p, pdt)
    _, L_inv_p, L_inv_T_p, M_p, G_p = lat_pre
    MG_p = M_p * G_p
    G_diag_p = jnp.diag(G_p)

    L_ew = ew["L_mat"] if "L_mat" in ew else jnp.diag(ew["L"])
    ew_dt = L_ew.dtype
    L_inv_ew = ew["L_inv"] if "L_inv" in ew else jnp.linalg.inv(L_ew)
    L_inv_T_ew = L_inv_ew.T
    L_mat_T_ew = L_ew.T
    R_vecs = ew["R_vecs"]
    G_vecs_T = ew["G_vecs"].T
    G_weights = ew["G_weights"]
    kappa = _const(ew["kappa"], ew_dt)
    eps = _eps_for_dtype(1e-12, ew_dt)
    same_ew_dt = (ew_dt == pdt)

    if atoms is None:
        v_bg_self = (
            _const(0.5 * n_e * (n_e - 1) * (-math.pi / (ew["vol"] * ew["kappa"] ** 2)), ew_dt)
            + _const(0.5 * n_e * ew["madelung"], ew_dt)
        )
        n_e_c = _const(n_e, ew_dt)

        def el_one(pp, rr, kv_u, kv_d=None):
            kv_dn = kv_u if kv_d is None else kv_d
            r_p = rr.astype(pdt)
            ee_base_p = _periodic_metric_base_ee_sym(r_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p)
            ke = analytical_ke(
                pp, r_p, kv_u, kv_dn, L_p, n_up, atoms=None, charges=None,
                trunk_dtype=tdt, phys_dtype=pdt,
                coord_block_size=coord_block_size, scan_dets=scan_dets,
                lat_pre=lat_pre, ee_base_pre=ee_base_p, en_base_pre=None,
                bloch_strategy=bloch_strategy,
            )
            s_ee = ee_base_p[0] if same_ew_dt else ee_base_p[0].astype(ew_dt)
            dr_w = (s_ee - jnp.round(s_ee)) @ L_mat_T_ew
            diff = dr_w[:, None, :] + R_vecs
            dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
            safe = jnp.where(dist > eps, dist, jnp.ones((), ew_dt))
            v_real = jnp.sum(jnp.where(dist > eps, lax.erfc(kappa * safe) / safe, jnp.zeros((), ew_dt)))

            r_ew = r_p if same_ew_dt else rr.astype(ew_dt)
            G_dot_r = r_ew @ G_vecs_T
            cos_G = jnp.sum(jnp.cos(G_dot_r), axis=0)
            sin_G = jnp.sum(jnp.sin(G_dot_r), axis=0)
            v_rec = _const(0.5, ew_dt) * jnp.sum(G_weights * (cos_G * cos_G + sin_G * sin_G - n_e_c))
            return ke + (v_real + v_rec + v_bg_self)

        return el_one

    atoms_p = atoms.astype(pdt)
    atoms_ew = atoms_p if same_ew_dt else atoms.astype(ew_dt)
    n_a = atoms.shape[0]
    if charges is not None:
        z_ew = jnp.asarray(charges, dtype=ew_dt)
    elif "charges" in ew:
        z_ew = ew["charges"].astype(ew_dt)
    else:
        z_ew = jnp.ones((n_a,), dtype=ew_dt)

    if "v_nn_real" in ew and charges is None:
        v_nn_real = ew["v_nn_real"]
    elif n_a >= 2:
        i_a, j_a = jnp.triu_indices(n_a, 1)
        s_nn = (atoms_ew[i_a] - atoms_ew[j_a]) @ L_inv_T_ew
        dr_nn_w = (s_nn - jnp.round(s_nn)) @ L_mat_T_ew
        diff_nn = dr_nn_w[:, None, :] + R_vecs
        dist_nn = jnp.sqrt(jnp.sum(diff_nn * diff_nn, axis=-1))
        safe_nn = jnp.where(dist_nn > eps, dist_nn, jnp.ones((), ew_dt))
        nn_erfc = jnp.sum(jnp.where(dist_nn > eps, lax.erfc(kappa * safe_nn) / safe_nn, jnp.zeros((), ew_dt)), axis=-1)
        v_nn_real = jnp.sum((z_ew[i_a] * z_ew[j_a]) * nn_erfc)
    else:
        v_nn_real = jnp.zeros((), dtype=ew_dt)

    if "cos_a" in ew and "sin_a" in ew and charges is None:
        cos_a, sin_a = ew["cos_a"], ew["sin_a"]
    else:
        G_dot_a = atoms_ew @ G_vecs_T
        cos_a = jnp.sum(z_ew[:, None] * jnp.cos(G_dot_a), axis=0)
        sin_a = jnp.sum(z_ew[:, None] * jnp.sin(G_dot_a), axis=0)

    if "sum_z2" in ew and charges is None:
        q2_sum = _const(float(n_e) + ew["sum_z2"], ew_dt)
        q_tot = _const(ew["sum_z"] - float(n_e), ew_dt)
    else:
        q2_sum = _const(float(n_e), ew_dt) + jnp.sum(z_ew ** 2)
        q_tot = jnp.sum(z_ew) - _const(float(n_e), ew_dt)

    bg_const = _const(-math.pi / (ew["vol"] * ew["kappa"] ** 2), ew_dt)
    v_const = (_const(0.5, ew_dt) * q2_sum * (_const(ew["madelung"], ew_dt) - bg_const)
               + _const(0.5, ew_dt) * (q_tot ** 2) * bg_const)
    v_static = v_nn_real + v_const

    def el_one(pp, rr, kv_u, kv_d=None):
        kv_dn = kv_u if kv_d is None else kv_d
        r_p = rr.astype(pdt)
        ee_base_p = _periodic_metric_base_ee_sym(r_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p)
        dr_en_p = r_p[:, None, :] - atoms_p[None, :, :]
        en_base_p = _periodic_metric_base(dr_en_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p)
        ke = analytical_ke(
            pp, r_p, kv_u, kv_dn, L_p, n_up, atoms=atoms_p, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
            coord_block_size=coord_block_size, scan_dets=scan_dets,
            lat_pre=lat_pre, ee_base_pre=ee_base_p, en_base_pre=en_base_p,
            bloch_strategy=bloch_strategy,
        )
        s_ee = ee_base_p[0] if same_ew_dt else ee_base_p[0].astype(ew_dt)
        dr_ee_w = (s_ee - jnp.round(s_ee)) @ L_mat_T_ew
        diff_ee = dr_ee_w[:, None, :] + R_vecs
        dist_ee = jnp.sqrt(jnp.sum(diff_ee * diff_ee, axis=-1))
        safe_ee = jnp.where(dist_ee > eps, dist_ee, jnp.ones((), ew_dt))
        v_ee_real = jnp.sum(jnp.where(dist_ee > eps, lax.erfc(kappa * safe_ee) / safe_ee, jnp.zeros((), ew_dt)))

        s_en = en_base_p[0] if same_ew_dt else en_base_p[0].astype(ew_dt)
        dr_en_w = (s_en - jnp.round(s_en)) @ L_mat_T_ew
        diff_en = dr_en_w[:, :, None, :] + R_vecs
        dist_en = jnp.sqrt(jnp.sum(diff_en * diff_en, axis=-1))
        safe_en = jnp.where(dist_en > eps, dist_en, jnp.ones((), ew_dt))
        en_erfc = jnp.sum(jnp.where(dist_en > eps, lax.erfc(kappa * safe_en) / safe_en, jnp.zeros((), ew_dt)), axis=-1)
        v_en_real = -jnp.sum(en_erfc * z_ew[None, :])

        r_ew = r_p if same_ew_dt else rr.astype(ew_dt)
        G_dot_r = r_ew @ G_vecs_T
        cos_e = jnp.sum(jnp.cos(G_dot_r), axis=0)
        sin_e = jnp.sum(jnp.sin(G_dot_r), axis=0)
        v_rec = _const(0.5, ew_dt) * jnp.sum(
            G_weights * ((cos_e - cos_a) ** 2 + (sin_e - sin_a) ** 2 - q2_sum)
        )
        return ke + (v_ee_real + v_en_real + v_rec + v_static)

    return el_one


def make_energy_fn(spec, coord_block_size=None, scan_dets=False, bloch_strategy="auto"):
    """Batched (local energy, log psi, (grad_re, grad_im)) supporting spin-unpolarized and polarized k-vectors."""
    n_up = int(spec["n_up"])
    L = _spec_lattice(spec)
    atoms, charges = spec["atoms"], spec.get("charges")
    tdt, pdt = _spec_dtypes(spec)

    el_one = _make_fused_local_energy_fn(
        spec, coord_block_size=coord_block_size, scan_dets=scan_dets,
        bloch_strategy=bloch_strategy,
    )

    def grad_re_im_one(pp, rr, ku, kd):
        return _log_psi_re_im_grads_single(pp, rr, ku, L, n_up, atoms, tdt, pdt, charges=charges, kv_d=kd)

    el_core = jax.jit(jax.vmap(lambda pp, rr, ku, kd: el_one(pp, rr, ku, kd), in_axes=(None, 0, 0, 0)))
    lp_core = jax.jit(jax.vmap(
        lambda pp, rr, ku, kd: ref_log_psi_complex(
            pp, rr, ku, kd, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        in_axes=(None, 0, 0, 0)))
    gr_core = jax.jit(jax.vmap(grad_re_im_one, in_axes=(None, 0, 0, 0)))

    def el_batch(pp, rr, kv_u, kv_d=None):
        ku, kd = _unpack_kv_pair(kv_u, kv_d)
        return el_core(pp, rr, ku, kd)

    def lp_batch(pp, rr, kv_u, kv_d=None):
        ku, kd = _unpack_kv_pair(kv_u, kv_d)
        return lp_core(pp, rr, ku, kd)

    def grad_re_im_batch(pp, rr, kv_u, kv_d=None):
        ku, kd = _unpack_kv_pair(kv_u, kv_d)
        return gr_core(pp, rr, ku, kd)

    return el_batch, lp_batch, grad_re_im_batch


def make_operator_step(spec, micro_batch, coord_block_size=None, scan_dets=False, bloch_strategy="auto"):
    """Stage-A Dual-Pass micro-batched operator (Pass 1 E_L -> Pass 2 surrogate gradient)."""
    n_up = int(spec["n_up"])
    L = _spec_lattice(spec)
    atoms, charges = spec["atoms"], spec.get("charges")
    tdt, pdt = _spec_dtypes(spec)
    m = int(micro_batch)
    el_one_fused = _make_fused_local_energy_fn(
        spec, coord_block_size=coord_block_size, scan_dets=scan_dets,
        bloch_strategy=bloch_strategy,
    )

    @jax.jit
    def operator_step(params, r_batch, kv_batch, kv_dn_batch=None):
        ku_batch, kd_batch = _unpack_kv_pair(kv_batch, kv_dn_batch)
        n_w = r_batch.shape[0]
        mb = min(m, n_w)
        if n_w % mb != 0:
            raise ValueError(f"micro_batch={mb} must divide n_walkers={n_w}")
        n_chunks = n_w // mb
        r_chunks = r_batch.reshape(n_chunks, mb, r_batch.shape[1], 3)
        ku_chunks = ku_batch.reshape(n_chunks, mb, ku_batch.shape[1], 3)
        kd_chunks = kd_batch.reshape(n_chunks, mb, kd_batch.shape[1], 3)

        _, el_chunks = lax.scan(
            lambda _, inp: (
                None,
                jax.vmap(lambda pp, rr, ku, kd: el_one_fused(pp, rr, ku, kd), in_axes=(None, 0, 0, 0))(
                    params, inp[0], inp[1], inp[2]
                ),
            ),
            None, (r_chunks, ku_chunks, kd_chunks),
        )
        el_all = lax.stop_gradient(el_chunks.reshape(-1))
        d_el = ref_clip_and_center_el(el_all)
        d_chunks = d_el.reshape(n_chunks, mb)

        def pass2_loss_mb(p, r_mb, ku_mb, kd_mb, d_mb):
            def surr(rr, ku, kd, de):
                lp = ref_log_psi_complex(
                    p, rr, ku, kd, L, n_up, atoms=atoms, charges=charges,
                    trunk_dtype=tdt, phys_dtype=pdt,
                )
                return _const(2.0, pdt) * (jnp.real(de) * jnp.real(lp) + jnp.imag(de) * jnp.imag(lp))
            return jnp.sum(jax.vmap(surr)(r_mb, ku_mb, kd_mb, d_mb))

        grad_mb_fn = jax.grad(pass2_loss_mb)

        def pass2_body(g_acc, chunk_in):
            r_mb, ku_mb, kd_mb, d_mb = chunk_in
            g_mb = grad_mb_fn(params, r_mb, ku_mb, kd_mb, d_mb)
            return jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_mb), None

        init_g = jax.tree_util.tree_map(jnp.zeros_like, params)
        g_sum, _ = lax.scan(pass2_body, init_g, (r_chunks, ku_chunks, kd_chunks, d_chunks))
        grad_mean = jax.tree_util.tree_map(lambda g: g / _const(n_w, pdt), g_sum)
        return el_all, grad_mean

    return operator_step


def make_vmc_step(spec, micro_batch, coord_block_size=None, scan_dets=False,
                  momentum_beta=0.85, optimizer="minsr",
                  kfac_damping=1e-3, kfac_ema_decay=0.95, kfac_norm_constraint=1e-3,
                  kfac_centered=False,
                  spring_damping=1e-3, spring_mu=0.90,
                  spring_shuffle=False, spring_relax=1.0, spring_epochs=1,
                  minsr_jac_dtype=None, minsr_damping_mode="isotropic", minsr_iso_damping=1e-3,
                  minsr_spring_mu=0.0, minsr_gram_precision=None,
                  cg_damping=1e-3, cg_iters=20, cg_tol=1e-6, cg_mu=0.0,
                  mcmc_proposal="isotropic", mcmc_aniso_ratio=3.2,
                  mcmc_aniso_rc=None, mcmc_aniso_z_thresh=1.5,
                  clip_mode="l2", max_update_norm=None, fs_norm_constraint=0.10,
                  coupling_guard=True, return_metrics=False,
                  bloch_strategy="auto", donate_carry=False):
    """Jitted full VMC step supporting ``minsr``, ``streaming_kfac``, ``streaming_spring``, and ``streaming_cgsr``."""
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}")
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
    if int(spring_epochs) < 1:
        raise ValueError(f"spring_epochs must be >= 1, got {spring_epochs!r}")
    if not (0.0 <= float(minsr_spring_mu) < 1.0):
        raise ValueError(f"minsr_spring_mu must be in [0, 1), got {minsr_spring_mu!r}")
    if not (0.0 <= float(cg_mu) < 1.0):
        raise ValueError(f"cg_mu must be in [0, 1), got {cg_mu!r}")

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

    n_w = n_twists * n_walkers
    m = int(micro_batch)
    if n_w % m != 0:
        raise ValueError(f"micro_batch={m} must divide n_twists*n_walkers={n_w}")
    n_chunks = n_w // m

    resolved_prop, _, _, _ = _resolve_mcmc_proposal(
        mcmc_proposal, atoms, charges=charges,
        aniso_z_thresh=mcmc_aniso_z_thresh, aniso_rc=mcmc_aniso_rc,
    )
    _check_coupling_guard(
        atoms, charges, optimizer, resolved_prop,
        spring_epochs=spring_epochs, n_chunks=n_chunks, coupling_guard=coupling_guard,
    )

    l2_cap = (0.80 if clip_mode == "l2" else 10.0) if max_update_norm is None else float(max_update_norm)

    mcmc_twist = make_mcmc_fn(
        lambda p, rr, kv: ref_log_psi_complex(
            p, rr, kv[0], kv[1], L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        L, n_walkers, int(spec["mcmc_steps"]), dtype=pdt, micro_batch=micro_batch,
        proposal=mcmc_proposal, atoms=atoms, charges=charges,
        aniso_ratio=mcmc_aniso_ratio, aniso_rc=mcmc_aniso_rc,
        aniso_z_thresh=mcmc_aniso_z_thresh,
    )

    kfac_n_loc = {}
    for wk, _ in _kfac_dense_pairs(spec["params"]):
        kfac_n_loc[wk] = float(n_e * n_e) if wk.startswith("w2") else float(n_e)
    for ok, n_sig in _kfac_orbital_specs(n_up, n_dn):
        kfac_n_loc[ok] = float(n_sig)

    el_one_fused = _make_fused_local_energy_fn(
        spec, coord_block_size=coord_block_size, scan_dets=scan_dets,
        bloch_strategy=bloch_strategy,
    )

    def _el_chunk(pp, rc, kuc, kdc):
        return jax.vmap(lambda r_i, ku_i, kd_i: el_one_fused(pp, r_i, ku_i, kd_i))(rc, kuc, kdc)

    def _apply_trust_region(dp_flat_in, dp_fs_in, lr_p):
        dp_l2 = jnp.linalg.norm(dp_flat_in)
        scale_l2 = jnp.minimum(_const(1.0, pdt), _const(l2_cap, pdt) / (dp_l2 + _const(1e-8, pdt)))
        if clip_mode == "fubini_study":
            step_fs = jnp.abs(lr_p) * dp_fs_in
            scale_fs = jnp.minimum(
                _const(1.0, pdt),
                _const(fs_norm_constraint, pdt) / (step_fs + _const(1e-12, pdt)),
            )
            scale = jnp.minimum(scale_fs, scale_l2)
        else:
            scale = scale_l2
        return dp_flat_in * scale, dp_l2, dp_fs_in, scale

    def step_body(carry, lr_val):
        p, opt_state, w_all, ss_all, rng_k = carry
        lr_p = jnp.asarray(lr_val, dtype=pdt)
        rng_k, k_mc, k_shuf = jax.random.split(rng_k, 3)
        w_all, ss_all, acc_tw = jax.vmap(lambda rw, kv, ss, kk: mcmc_twist(p, rw, kv, ss, kk))(
            w_all, (kvecs_up_arr, kvecs_dn_arr), ss_all, jax.random.split(k_mc, n_twists)
        )
        acc_mean = jnp.mean(acc_tw)
        ss_mean = jnp.mean(ss_all)

        r_flat = w_all.reshape(n_w, n_e, 3)
        ku_flat = jnp.repeat(kvecs_up_arr, n_walkers, axis=0)
        kd_flat = jnp.repeat(kvecs_dn_arr, n_walkers, axis=0)
        r_chunks = r_flat.reshape(n_chunks, m, n_e, 3)
        ku_chunks = ku_flat.reshape(n_chunks, m, kvecs_up_arr.shape[1], 3)
        kd_chunks = kd_flat.reshape(n_chunks, m, kvecs_dn_arr.shape[1], 3)

        # --- Pass 1: local energies, micro-batched ---
        _, el_chunks = lax.scan(
            lambda _, inp: (None, _el_chunk(p, inp[0], inp[1], inp[2])),
            None, (r_chunks, ku_chunks, kd_chunks),
        )
        el_all = lax.stop_gradient(el_chunks.reshape(-1))
        d_tw = jax.vmap(ref_clip_and_center_el)(el_all.reshape(n_twists, n_walkers))
        d_flat = d_tw.reshape(-1)
        inv_nw = _const(1.0 / n_w, pdt)

        if optimizer == "minsr":
            p_flat_ref, unflatten_p = ravel_pytree(p)
            n_params_flat = p_flat_ref.shape[0]

            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw
            inv_nwalkers = _const(1.0 / n_walkers, pdt)

            def mean_grad_tw(_, inp_tw):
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
                return None, (sum_r * inv_nwalkers, sum_i * inv_nwalkers)

            _, (mu_re_tw, mu_im_tw) = lax.scan(mean_grad_tw, None, (w_all, kvecs_up_arr, kvecs_dn_arr))

            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
            tw_chunks = tw_idx_flat.reshape(n_chunks, m)

            def grad_chunk_centered(_, inp):
                rc, kuc, kdc, tc = inp
                g_re, g_im = jax.vmap(
                    lambda rr, ku, kd: _log_psi_re_im_grads_single(
                        p, rr, ku, L, n_up, atoms, tdt, pdt, charges=charges, kv_d=kd
                    )
                )(rc, kuc, kdc)
                u_re = (_flatten_batch_tree(g_re).astype(pdt) - mu_re_tw[tc]).astype(jdt)
                u_im = (_flatten_batch_tree(g_im).astype(pdt) - mu_im_tw[tc]).astype(jdt)
                return None, jnp.concatenate([u_re, u_im], axis=0)

            _, O_chunks = lax.scan(grad_chunk_centered, None, (r_chunks, ku_chunks, kd_chunks, tw_chunks))
            O = O_chunks.reshape(2 * n_w, n_params_flat)

            d_chunks = d_flat.reshape(n_chunks, m)
            rhs = jnp.concatenate([
                _const(2.0, pdt) * jnp.real(d_chunks),
                _const(2.0, pdt) * jnp.imag(d_chunks),
            ], axis=1).reshape(2 * n_w)

            T_mat = inv_nw * lax.dot_general(
                O, O, (((1,), (1,)), ((), ())), precision=gram_prec
            ).astype(pdt)
            diag_idx = jnp.arange(2 * n_w)
            if minsr_damping_mode == "isotropic":
                reg_vec = jnp.full((2 * n_w,), _const(minsr_iso_damping, pdt), dtype=pdt)
            elif minsr_damping_mode == "adaptive":
                lam_adapt = _const(1e-3, pdt) * jnp.mean(T_mat[diag_idx, diag_idx]) + _const(minsr_iso_damping, pdt)
                reg_vec = jnp.full((2 * n_w,), lam_adapt, dtype=pdt)
            else:  # legacy sample-diagonal "lm"
                reg_vec = _const(1e-3, pdt) * T_mat[diag_idx, diag_idx] + _const(1e-4, pdt)
            T_reg = T_mat.at[diag_idx, diag_idx].add(reg_vec)

            if float(minsr_spring_mu) > 0.0:
                prev_dp_flat, unflatten = ravel_pytree(opt_state)
                dp_prior = _const(float(minsr_spring_mu), pdt) * prev_dp_flat.astype(pdt)
                u_prior = lax.dot_general(O, dp_prior.astype(jdt), (((1,), (0,)), ((), ()))).astype(pdt)
                v_coeff = jax.scipy.linalg.solve(T_reg, rhs - u_prior, assume_a="pos")
                dp_flat = dp_prior + inv_nw * lax.dot_general(
                    O, v_coeff.astype(jdt), (((0,), (0,)), ((), ()))
                ).astype(pdt)
                if clip_mode == "fubini_study" or return_metrics:
                    O_dp = u_prior + (T_mat @ v_coeff)
                    dp_fs_raw = jnp.sqrt(jnp.maximum(inv_nw * jnp.dot(O_dp, O_dp), _const(0.0, pdt)))
                else:
                    dp_fs_raw = _const(0.0, pdt)
                dp_flat, dp_l2_raw, dp_fs_raw, clip_scale = _apply_trust_region(dp_flat, dp_fs_raw, lr_p)
                dp = unflatten(dp_flat)
                new_opt = dp
                p = jax.tree_util.tree_map(lambda param, d: param - lr_p * d, p, dp)
            else:
                v_coeff = jax.scipy.linalg.solve(T_reg, rhs, assume_a="pos")
                dp_flat = inv_nw * lax.dot_general(
                    O, v_coeff.astype(jdt), (((0,), (0,)), ((), ()))
                ).astype(pdt)
                if clip_mode == "fubini_study" or return_metrics:
                    Tv = T_mat @ v_coeff
                    dp_fs_raw = jnp.sqrt(jnp.maximum(inv_nw * jnp.dot(Tv, Tv), _const(0.0, pdt)))
                else:
                    dp_fs_raw = _const(0.0, pdt)
                dp_flat, dp_l2_raw, dp_fs_raw, clip_scale = _apply_trust_region(dp_flat, dp_fs_raw, lr_p)
                dp = unflatten_p(dp_flat)
                beta = _const(momentum_beta, pdt)
                new_opt = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state, dp)
                p = jax.tree_util.tree_map(lambda param, v: param - v, p, new_opt)

        elif optimizer == "streaming_kfac":
            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw
            inv_nwalkers = _const(1.0 / n_walkers, pdt)
            inv_ntw = _const(1.0 / n_twists, pdt)

            def kfac_twist(tw_acc, inp_tw):
                g_tw_acc, A_tw_acc, G_tw_acc, F_tw_acc = tw_acc
                r_tw, ku_tw, kd_tw, d_tw_i = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)
                dc_tw = d_tw_i.reshape(n_loc_c, mb_tw)
                kuc_mb = jnp.broadcast_to(ku_tw[None, :, :], (mb_tw, ku_tw.shape[0], 3))
                kdc_mb = jnp.broadcast_to(kd_tw[None, :, :], (mb_tw, kd_tw.shape[0], 3))

                def kfac_chunk(acc, inp):
                    g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc = acc
                    rc, dc = inp
                    gv, gr, gi, fsq, Aw, Gw, gzrw, gziw = jax.vmap(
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
                    gzr_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), gzr_acc, gzrw)
                    gzi_acc = jax.tree_util.tree_map(lambda a, b: a + sum0(b), gzi_acc, gziw)
                    return (g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc), None

                gz_zero = {
                    k: jnp.zeros(opt_state["G"][k].shape[:-1], dtype=pdt)
                    for k in opt_state["G"].keys()
                }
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
                g_t = jax.tree_util.tree_map(lambda x: x * inv_nwalkers, g_sum)
                mu_re_t = jax.tree_util.tree_map(lambda x: x * inv_nwalkers, gr_sum)
                mu_im_t = jax.tree_util.tree_map(lambda x: x * inv_nwalkers, gi_sum)
                F_t = jax.tree_util.tree_map(
                    lambda fs, mr, mi: jnp.maximum(fs * inv_nwalkers - mr ** 2 - mi ** 2, _const(0.0, pdt)),
                    f_sum, mu_re_t, mu_im_t,
                )
                A_t = jax.tree_util.tree_map(lambda x: x * inv_nwalkers, A_sum)
                G_t = jax.tree_util.tree_map(lambda x: x * inv_nwalkers, G_sum)
                if kfac_centered:
                    G_centered = {}
                    for k in G_t.keys():
                        n_loc_k = _const(kfac_n_loc[k], pdt)
                        mr_k = gzr_sum[k] * inv_nwalkers
                        mi_k = gzi_sum[k] * inv_nwalkers
                        if mr_k.ndim == 1:
                            corr = n_loc_k * (jnp.outer(mr_k, mr_k) + jnp.outer(mi_k, mi_k))
                        else:
                            corr = n_loc_k * (
                                jnp.einsum("ki,kj->kij", mr_k, mr_k)
                                + jnp.einsum("ki,kj->kij", mi_k, mi_k)
                            )
                        G_centered[k] = G_t[k] - corr
                    G_t = G_centered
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
                kfac_twist, init_tw_acc, (w_all, kvecs_up_arr, kvecs_dn_arr, d_tw)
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

        elif optimizer == "streaming_cgsr":
            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
            tw_chunks = tw_idx_flat.reshape(n_chunks, m)
            p_flat_ref, unflatten = ravel_pytree(p)

            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw

            def mean_and_var_tw(inp_tw):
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
                inv_loc = _const(1.0 / n_walkers, pdt)
                mre_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc, sre))
                mim_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc, sim))
                gv_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc, gvar))
                d_mean_re = _const(2.0, pdt) * jnp.mean(jnp.real(d_tw_i).astype(pdt))
                d_mean_im = _const(2.0, pdt) * jnp.mean(jnp.imag(d_tw_i).astype(pdt))
                gv_flat = gv_flat.astype(pdt) - d_mean_re * mre_flat.astype(pdt) - d_mean_im * mim_flat.astype(pdt)
                return mre_flat.astype(pdt), mim_flat.astype(pdt), gv_flat.astype(pdt)

            mu_re_tw, mu_im_tw, gv_tw = lax.map(mean_and_var_tw, (w_all, kvecs_up_arr, kvecs_dn_arr, d_tw))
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
                    mv_chunk, (z_tree, z_tw, z_tw), (r_chunks, ku_chunks, kd_chunks, tw_chunks)
                )
                sum_flat, _ = ravel_pytree(sum_tree)
                corr_flat = (qre_tw @ mu_re_tw) + (qim_tw @ mu_im_tw)
                return inv_nw * (sum_flat.astype(pdt) - corr_flat) + lam_cg * v_flat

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
            dp_flat, dp_l2_raw, dp_fs_raw, clip_scale = _apply_trust_region(dp_flat, dp_fs_raw, lr_p)
            dp = unflatten(dp_flat)
            if has_cg_mu:
                p = jax.tree_util.tree_map(lambda param, d: param - lr_p * d, p, dp)
                new_opt = {"vel": dp, "step": opt_state["step"] + jnp.int32(1)}
            else:
                beta = _const(momentum_beta, pdt)
                vel = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state["vel"], dp)
                p = jax.tree_util.tree_map(lambda param, v: param - v, p, vel)
                new_opt = {"vel": vel, "step": opt_state["step"] + jnp.int32(1)}

        else:  # optimizer == "streaming_spring"
            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw

            def mean_grad_tw(inp_tw):
                r_tw, ku_tw, kd_tw = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)

                def sum_re_im(q, r_mb):
                    lps = jax.vmap(
                        lambda rr: ref_log_psi_complex(
                            q, rr, ku_tw, kd_tw, L, n_up, atoms=atoms, charges=charges,
                            trunk_dtype=tdt, phys_dtype=pdt,
                        )
                    )(r_mb)
                    return jnp.sum(jnp.real(lps)), jnp.sum(jnp.imag(lps))

                def acc_mb(acc, r_mb):
                    sre, sim = acc
                    _, vjp_fn = jax.vjp(lambda q: sum_re_im(q, r_mb), p)
                    one, zero = jnp.ones((), dtype=pdt), jnp.zeros((), dtype=pdt)
                    (gr,) = vjp_fn((one, zero))
                    (gi,) = vjp_fn((zero, one))
                    return (
                        jax.tree_util.tree_map(lambda a, b: a + b.astype(pdt), sre, gr),
                        jax.tree_util.tree_map(lambda a, b: a + b.astype(pdt), sim, gi),
                    ), None

                z0 = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p)
                (sre, sim), _ = lax.scan(acc_mb, (z0, z0), rc_tw)
                inv_loc = _const(1.0 / n_walkers, pdt)
                mre_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc, sre))
                mim_flat, _ = ravel_pytree(jax.tree_util.tree_map(lambda x: x * inv_loc, sim))
                return mre_flat.astype(pdt), mim_flat.astype(pdt)

            mu_re_tw, mu_im_tw = lax.map(mean_grad_tw, (w_all, kvecs_up_arr, kvecs_dn_arr))

            prev_dp_flat, unflatten = ravel_pytree(opt_state["vel"])
            dp_init = _const(spring_mu, pdt) * prev_dp_flat.astype(pdt)
            lam_sp = _const(spring_damping, pdt)
            relax_sp = _const(spring_relax, pdt)
            eye_2m = jnp.eye(2 * m, dtype=pdt)
            all_idx = jnp.arange(n_w)

            def spring_block_body(carry_sp, inp):
                dp_cur, v_re, v_im = carry_sp
                rc, kuc, kdc, dc, twc, idx_c = inp
                g_re, g_im = jax.vmap(
                    lambda rr, ku, kd: _log_psi_re_im_grads_single(
                        p, rr, ku, L, n_up, atoms, tdt, pdt, charges=charges, kv_d=kd
                    )
                )(rc, kuc, kdc)
                u_re = _flatten_batch_tree(g_re).astype(pdt) - mu_re_tw[twc]
                u_im = _flatten_batch_tree(g_im).astype(pdt) - mu_im_tw[twc]
                O_blk = jnp.concatenate([u_re, u_im], axis=0)
                rhs_blk = jnp.concatenate([_const(2.0, pdt) * jnp.real(dc),
                                           _const(2.0, pdt) * jnp.imag(dc)], axis=0)
                v_blk = jnp.concatenate([v_re[idx_c], v_im[idx_c]], axis=0)
                T_blk = inv_nw * (O_blk @ O_blk.T)
                resid = rhs_blk - (O_blk @ dp_cur) - lam_sp * v_blk
                dv = jax.scipy.linalg.solve(T_blk + lam_sp * eye_2m, resid, assume_a="pos")
                dv_r = relax_sp * dv
                v_re_next = v_re.at[idx_c].add(dv_r[:m])
                v_im_next = v_im.at[idx_c].add(dv_r[m:])
                dp_next = dp_cur + inv_nw * (O_blk.T @ dv_r)
                return (dp_next, v_re_next, v_im_next), None

            init_sp = (dp_init, jnp.zeros((n_w,), dtype=pdt), jnp.zeros((n_w,), dtype=pdt))
            if int(spring_epochs) == 1:
                if spring_shuffle:
                    perm = jax.random.permutation(k_shuf, n_w)
                    r_sp = r_flat[perm].reshape(n_chunks, m, n_e, 3)
                    ku_sp = ku_flat[perm].reshape(n_chunks, m, kvecs_up_arr.shape[1], 3)
                    kd_sp = kd_flat[perm].reshape(n_chunks, m, kvecs_dn_arr.shape[1], 3)
                    d_sp = d_flat[perm].reshape(n_chunks, m)
                    tw_sp = tw_idx_flat[perm].reshape(n_chunks, m)
                    idx_sp = perm.reshape(n_chunks, m)
                else:
                    r_sp, ku_sp, kd_sp = r_chunks, ku_chunks, kd_chunks
                    d_sp = d_flat.reshape(n_chunks, m)
                    tw_sp = tw_idx_flat.reshape(n_chunks, m)
                    idx_sp = all_idx.reshape(n_chunks, m)
                (dp_flat, _, _), _ = lax.scan(spring_block_body, init_sp, (r_sp, ku_sp, kd_sp, d_sp, tw_sp, idx_sp))
            else:
                epoch_keys = jax.random.split(k_shuf, int(spring_epochs))
                d_chunks_sp = d_flat.reshape(n_chunks, m)
                tw_chunks_sp = tw_idx_flat.reshape(n_chunks, m)
                idx_chunks_sp = all_idx.reshape(n_chunks, m)

                def spring_epoch_body(sp_ep, k_ep):
                    if spring_shuffle:
                        perm = jax.random.permutation(k_ep, n_w)
                        r_ep = r_flat[perm].reshape(n_chunks, m, n_e, 3)
                        ku_ep = ku_flat[perm].reshape(n_chunks, m, kvecs_up_arr.shape[1], 3)
                        kd_ep = kd_flat[perm].reshape(n_chunks, m, kvecs_dn_arr.shape[1], 3)
                        d_ep = d_flat[perm].reshape(n_chunks, m)
                        tw_ep = tw_idx_flat[perm].reshape(n_chunks, m)
                        idx_ep = perm.reshape(n_chunks, m)
                    else:
                        r_ep, ku_ep, kd_ep = r_chunks, ku_chunks, kd_chunks
                        d_ep, tw_ep, idx_ep = d_chunks_sp, tw_chunks_sp, idx_chunks_sp
                    sp_out, _ = lax.scan(spring_block_body, sp_ep, (r_ep, ku_ep, kd_ep, d_ep, tw_ep, idx_ep))
                    return sp_out, None

                (dp_flat, _, _), _ = lax.scan(spring_epoch_body, init_sp, epoch_keys)

            if clip_mode == "fubini_study" or return_metrics:
                dp_tree_tmp = unflatten(dp_flat)
                mu_re_dot_dp = mu_re_tw @ dp_flat
                mu_im_dot_dp = mu_im_tw @ dp_flat
                tw_chunks_fs = tw_idx_flat.reshape(n_chunks, m)

                def fs_jvp_chunk(acc, inp):
                    rc, kuc, kdc, twc = inp

                    def f_mb(q):
                        lps = jax.vmap(
                            lambda rr, ku, kd: ref_log_psi_complex(
                                q, rr, ku, kd, L, n_up, atoms=atoms, charges=charges,
                                trunk_dtype=tdt, phys_dtype=pdt,
                            )
                        )(rc, kuc, kdc)
                        return jnp.real(lps).astype(pdt), jnp.imag(lps).astype(pdt)

                    _, (q_re, q_im) = jax.jvp(f_mb, (p,), (dp_tree_tmp,))
                    qt_re = q_re - mu_re_dot_dp[twc]
                    qt_im = q_im - mu_im_dot_dp[twc]
                    return acc + jnp.sum(qt_re ** 2 + qt_im ** 2), None

                fs_sum_sq, _ = lax.scan(
                    fs_jvp_chunk, _const(0.0, pdt), (r_chunks, ku_chunks, kd_chunks, tw_chunks_fs)
                )
                dp_fs_raw = jnp.sqrt(jnp.maximum(inv_nw * fs_sum_sq, _const(0.0, pdt)))
            else:
                dp_fs_raw = _const(0.0, pdt)

            dp_flat, dp_l2_raw, dp_fs_raw, clip_scale = _apply_trust_region(dp_flat, dp_fs_raw, lr_p)
            dp = unflatten(dp_flat)
            p = jax.tree_util.tree_map(lambda param, d: param - lr_p * d, p, dp)
            new_opt = {"vel": dp, "step": opt_state["step"] + jnp.int32(1)}

        el_re = jnp.real(el_all).astype(pdt)
        e_mean = jnp.mean(el_re) / _const(n_e, pdt)
        v_mean = jnp.var(el_re) / _const(n_e, pdt)
        if return_metrics:
            metrics = {
                "acc_mean": acc_mean,
                "ss_mean": ss_mean,
                "dp_l2_norm": dp_l2_raw,
                "dp_fs_norm": dp_fs_raw,
                "clip_scale": clip_scale,
                "was_clipped": (clip_scale < _const(0.999999, pdt)).astype(pdt),
            }
            return (p, new_opt, w_all, ss_all, rng_k), (e_mean, v_mean, metrics)
        return (p, new_opt, w_all, ss_all, rng_k), (e_mean, v_mean)

    return jax.jit(step_body, donate_argnums=(0,)) if donate_carry else jax.jit(step_body)


def make_vmc_train_block(spec, micro_batch, block_steps=10, coord_block_size=None,
                         scan_dets=False, momentum_beta=0.85, optimizer="minsr",
                         bloch_strategy="auto", donate_carry=False, **opt_kwargs):
    single_step = make_vmc_step(
        spec, micro_batch, coord_block_size=coord_block_size,
        scan_dets=scan_dets, momentum_beta=momentum_beta,
        optimizer=optimizer, bloch_strategy=bloch_strategy,
        donate_carry=False, **opt_kwargs,
    )

    def block_fn(carry, lr_val):
        return lax.scan(lambda c, _: single_step(c, lr_val), carry, None, length=int(block_steps))

    return jax.jit(block_fn, donate_argnums=(0,)) if donate_carry else jax.jit(block_fn)


def make_burnin_fn(spec, micro_batch, burnin_steps=20, step_size=0.40,
                   proposal="isotropic", aniso_ratio=3.2, aniso_rc=None,
                   aniso_z_thresh=1.5, adapt_every=None, adapt_factor=1.02,
                   return_step_size=False):
    L = _spec_lattice(spec)
    atoms, charges = spec["atoms"], spec.get("charges")
    n_up = int(spec["n_up"])
    n_twists, n_walkers = int(spec["n_twists"]), int(spec["n_walkers"])
    kvecs_up_arr, kvecs_dn_arr = _spec_kvecs(spec)
    tdt, pdt = _spec_dtypes(spec)

    log_psi_fn = lambda p, rr, kv: ref_log_psi_complex(
        p, rr, kv[0], kv[1], L, n_up, atoms=atoms, charges=charges,
        trunk_dtype=tdt, phys_dtype=pdt,
    )

    if adapt_every is None or int(adapt_every) >= int(burnin_steps):
        mcmc_twist = make_mcmc_fn(
            log_psi_fn, L, n_walkers, int(burnin_steps), dtype=pdt, micro_batch=micro_batch,
            proposal=proposal, atoms=atoms, charges=charges,
            aniso_ratio=aniso_ratio, aniso_rc=aniso_rc, aniso_z_thresh=aniso_z_thresh,
            adapt_factor=adapt_factor,
        )

        @jax.jit
        def burnin(params, w_all, rng_k):
            ss = jnp.full((n_twists,), step_size, dtype=pdt)
            w_out, ss_out, acc = jax.vmap(lambda rw, kv, s, kk: mcmc_twist(params, rw, kv, s, kk))(
                w_all, (kvecs_up_arr, kvecs_dn_arr), ss, jax.random.split(rng_k, n_twists)
            )
            if return_step_size:
                return w_out, ss_out, jnp.mean(acc)
            return w_out, jnp.mean(acc)

        return burnin

    chunk_st = max(1, int(adapt_every))
    n_rounds = int(burnin_steps) // chunk_st
    rem_st = int(burnin_steps) % chunk_st
    mcmc_chunk = make_mcmc_fn(
        log_psi_fn, L, n_walkers, chunk_st, dtype=pdt, micro_batch=micro_batch,
        proposal=proposal, atoms=atoms, charges=charges,
        aniso_ratio=aniso_ratio, aniso_rc=aniso_rc, aniso_z_thresh=aniso_z_thresh,
        adapt_factor=adapt_factor,
    )
    mcmc_rem = (
        make_mcmc_fn(
            log_psi_fn, L, n_walkers, rem_st, dtype=pdt, micro_batch=micro_batch,
            proposal=proposal, atoms=atoms, charges=charges,
            aniso_ratio=aniso_ratio, aniso_rc=aniso_rc, aniso_z_thresh=aniso_z_thresh,
            adapt_factor=adapt_factor,
        )
        if rem_st > 0 else None
    )

    @jax.jit
    def burnin_adaptive(params, w_all, rng_k):
        ss0 = jnp.full((n_twists,), step_size, dtype=pdt)

        def one_round(c, _):
            w_c, ss_c, k_c = c
            k_c, k_step = jax.random.split(k_c)
            w_n, ss_n, acc_n = jax.vmap(lambda rw, kv, s, kk: mcmc_chunk(params, rw, kv, s, kk))(
                w_c, (kvecs_up_arr, kvecs_dn_arr), ss_c, jax.random.split(k_step, n_twists)
            )
            return (w_n, ss_n, k_c), jnp.mean(acc_n)

        (w_out, ss_out, k_out), accs = lax.scan(one_round, (w_all, ss0, rng_k), None, length=n_rounds)
        mean_acc = jnp.mean(accs)
        if mcmc_rem is not None:
            w_out, ss_out, acc_r = jax.vmap(lambda rw, kv, s, kk: mcmc_rem(params, rw, kv, s, kk))(
                w_out, (kvecs_up_arr, kvecs_dn_arr), ss_out, jax.random.split(k_out, n_twists)
            )
            mean_acc = (mean_acc * _const(float(n_rounds * chunk_st), pdt)
                        + jnp.mean(acc_r) * _const(float(rem_st), pdt)) / _const(float(burnin_steps), pdt)
        if return_step_size:
            return w_out, ss_out, mean_acc
        return w_out, mean_acc

    return burnin_adaptive


def init_carry(spec, step_size=0.50, optimizer="minsr"):
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}")
    p = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), spec["params"])
    w = jnp.array(spec["walkers"], copy=True)
    _, pdt = _spec_dtypes(spec)
    ss = jnp.full((int(spec["n_twists"]),), step_size, dtype=pdt)
    if optimizer == "minsr":
        opt_state = jax.tree_util.tree_map(jnp.zeros_like, p)
    elif optimizer == "streaming_kfac":
        opt_state = _kfac_init_state(p, int(spec["n_e"]), int(spec["n_up"]), pdt)
    else:
        opt_state = {
            "vel": jax.tree_util.tree_map(jnp.zeros_like, p),
            "step": jnp.zeros((), dtype=jnp.int32),
        }
    return (p, opt_state, w, ss, jax.random.PRNGKey(int(spec["seed"]) + 100))
