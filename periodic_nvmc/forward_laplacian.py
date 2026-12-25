"""Analytic pair-sparse Forward Laplacian and coordinate-blocked complex LU Jacobi trace."""

import math

import jax
import jax.numpy as jnp
from jax import lax

from .ansatz import (
    _ENV_SCAN_ELEM_THRESHOLD,
    _eval_metric_for_eps,
    _periodic_metric_base,
    _periodic_metric_base_ee_sym,
    _periodic_metric_dist_and_derivs,
)
from .config import (
    _cast_nested,
    _cast_trunk_params,
    _const,
    _eps_for_dtype,
    _has_z_feature,
    _infer_n_layers,
    _is_heg_trans_inv,
    _is_per_orbital_env,
    _is_spin_split,
    _resolve_coord_block_size,
    _select_bloch_strategy,
    cplx_of,
)
from .ewald import _lattice_tensors, _normalize_charges


def _analytical_kato_jastrow(r, n_up, atoms, L, alpha_para, alpha_anti, beta_en,
                             charges=None, eps_reg=1e-12, phys_dtype=None,
                             ee_base=None, en_base=None):
    """Exact analytic value, gradient, and Laplacian of periodic Kato Jastrow (general L, Z_I)."""
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    r = r.astype(dt)
    L = jnp.asarray(L, dtype=dt)
    alpha_para = jnp.asarray(alpha_para, dt)
    alpha_anti = jnp.asarray(alpha_anti, dt)
    beta_en = jnp.asarray(beta_en, dt)
    eps = _eps_for_dtype(eps_reg, dt)

    n_e = r.shape[0]
    zero = jnp.zeros((), dt)
    eye = jnp.eye(n_e, dtype=bool)
    if ee_base is not None and len(ee_base) == 8:
        dsq_u, q_u, hlap_u = ee_base[7]
        i_idx, j_idx = jnp.triu_indices(n_e, 1)
        d_u, g_d_u, g_d_sq_u, lap_d_u = _eval_metric_for_eps(dsq_u, q_u, hlap_u, eps)
        spins = jnp.arange(n_e) < n_up
        same_u = spins[i_idx] == spins[j_idx]
        c_u = jnp.where(same_u, _const(0.25, dt), _const(0.50, dt))
        a_u = jnp.where(same_u, jnp.abs(alpha_para) + _const(1e-3, dt), jnp.abs(alpha_anti) + _const(1e-3, dt))
        ca2_u = c_u * (a_u * a_u)
        inv_denom_u = _const(1.0, dt) / (a_u + d_u)
        u_u = -ca2_u * inv_denom_u
        u_prime_u = -u_u * inv_denom_u
        u_pprime_u = _const(-2.0, dt) * u_prime_u * inv_denom_u

        val_ee = jnp.sum(u_u)
        f_u = u_prime_u[:, None] * g_d_u
        grad_ee = jnp.zeros((n_e, 3), dtype=dt).at[i_idx].add(f_u).at[j_idx].add(-f_u)
        lap_ee = _const(2.0, dt) * jnp.sum(u_pprime_u * g_d_sq_u + u_prime_u * lap_d_u)
    else:
        if ee_base is None:
            dr_ee = r[:, None, :] - r[None, :, :]
            _, L_inv, L_inv_T, M, G = _lattice_tensors(L, dt)
            _, _, _, _, dsq_ee, q_cart_ee, half_lap_ee = _periodic_metric_base(
                dr_ee, L_inv, L_inv_T, M, M * G, jnp.diag(G)
            )
        else:
            _, _, _, _, dsq_ee, q_cart_ee, half_lap_ee = ee_base[:7]

        d_ee = jnp.sqrt(jnp.where(eye, jnp.ones((), dt), dsq_ee + eps))
        inv_d_ee = _const(1.0, dt) / d_ee
        g_d_ee = q_cart_ee * inv_d_ee[:, :, None]
        g_d_sq = jnp.sum(g_d_ee * g_d_ee, axis=-1)
        lap_d_ee = (half_lap_ee - g_d_sq) * inv_d_ee

        spins = jnp.arange(n_e) < n_up
        same_spin = spins[:, None] == spins[None, :]
        c_mat = jnp.where(same_spin, _const(0.25, dt), _const(0.50, dt))
        a_mat = jnp.where(same_spin, jnp.abs(alpha_para) + _const(1e-3, dt), jnp.abs(alpha_anti) + _const(1e-3, dt))

        ca2 = c_mat * (a_mat * a_mat)
        inv_denom = _const(1.0, dt) / (a_mat + d_ee)
        u_mat = -ca2 * inv_denom
        u_prime = -u_mat * inv_denom
        u_pprime = _const(-2.0, dt) * u_prime * inv_denom

        not_eye = ~eye
        val_ee = _const(0.5, dt) * jnp.sum(jnp.where(not_eye, u_mat, zero))
        u_prime_masked = jnp.where(not_eye, u_prime, zero)
        grad_ee = jnp.sum(u_prime_masked[:, :, None] * g_d_ee, axis=1)
        lap_ee = jnp.sum(jnp.where(not_eye, u_pprime * g_d_sq + u_prime * lap_d_ee, zero))

    if atoms is not None:
        atoms = atoms.astype(dt)
        z_arr = _normalize_charges(atoms, charges, dt)
        if en_base is None:
            dr_en = r[:, None, :] - atoms[None, :, :]
            _, _, d_en, g_d_en, g_en_sq, lap_d_en = _periodic_metric_dist_and_derivs(dr_en, L, eps)
        else:
            _, _, _, _, dsq_en, q_cart_en, half_lap_en = en_base
            d_en, g_d_en, g_en_sq, lap_d_en = _eval_metric_for_eps(dsq_en, q_cart_en, half_lap_en, eps)
        b_base = jnp.abs(beta_en) + _const(1e-3, dt)
        b_i = b_base / jnp.maximum(z_arr, _const(1e-6, dt))
        zb2 = z_arr * (b_i * b_i)
        inv_denom_en = _const(1.0, dt) / (b_i[None, :] + d_en)
        v_en = zb2[None, :] * inv_denom_en
        v_prime = -v_en * inv_denom_en
        v_pprime = _const(-2.0, dt) * v_prime * inv_denom_en
        return (val_ee + jnp.sum(v_en),
                grad_ee + jnp.sum(v_prime[:, :, None] * g_d_en, axis=1),
                lap_ee + jnp.sum(v_pprime * g_en_sq + v_prime * lap_d_en))
    return val_ee, grad_ee, lap_ee


def _env_derivs(r, atoms, L, env_scale, charges=None, phys_dtype=None, en_005=None):
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    r = r.astype(dt)
    L = jnp.asarray(L, dtype=dt)
    n_e = r.shape[0]
    if atoms is None:
        return jnp.ones((n_e,), dtype=dt), jnp.zeros((n_e, 3), dtype=dt), jnp.zeros((n_e,), dtype=dt)
    atoms = atoms.astype(dt)
    z_arr = _normalize_charges(atoms, charges, dt)
    alpha_a = _const(0.8, dt) * z_arr
    if en_005 is None:
        dr = r[:, None, :] - atoms[None, :, :]
        _, _, D, g_D, g_D_sq, lap_D = _periodic_metric_dist_and_derivs(dr, L, _const(0.05, dt))
    else:
        D, g_D, g_D_sq, lap_D = en_005
    exp_term = jnp.exp(-alpha_a[None, :] * D)
    sc = jnp.abs(jnp.asarray(env_scale, dt))
    return (
        1.0 + sc * jnp.sum(exp_term, axis=-1),
        sc * jnp.sum((-alpha_a[None, :, None]) * exp_term[:, :, None] * g_D, axis=1),
        sc * jnp.sum(exp_term * ((alpha_a[None, :] ** 2) * g_D_sq - alpha_a[None, :] * lap_D), axis=-1),
    )


def _per_orbital_env_derivs(en_005, env_pi, env_sigma, offset, n_sigma, dt, scan_dets=False):
    """Exact value, gradient, and Laplacian of per-orbital periodic envelopes per determinant."""
    n_det, _, n_a = env_pi.shape
    if n_sigma == 0:
        return (
            jnp.zeros((n_det, 0, 0), dtype=dt),
            jnp.zeros((n_det, 0, 0, 3), dtype=dt),
            jnp.zeros((n_det, 0, 0), dtype=dt),
        )
    D, gD, gDsq, lapD = en_005
    D_s = D[offset:offset + n_sigma].astype(dt)
    gD_s = gD[offset:offset + n_sigma].astype(dt)
    gDsq_s = gDsq[offset:offset + n_sigma].astype(dt)
    lapD_s = lapD[offset:offset + n_sigma].astype(dt)
    pi_all = env_pi.astype(dt)
    sig_all = jax.nn.softplus(env_sigma.astype(dt)) + _const(0.05, dt)

    def _one_det(pi_k, sig_k):
        phi_k = pi_k[None, :, :] * jnp.exp(-sig_k[None, :, :] * D_s[:, None, :])
        E_k = jnp.sum(phi_k, axis=-1)
        gE_k = jnp.einsum("ija,iad->ijd", (-sig_k[None, :, :]) * phi_k, gD_s)
        lapE_k = jnp.sum(
            phi_k * ((sig_k[None, :, :] ** 2) * gDsq_s[:, None, :] - sig_k[None, :, :] * lapD_s[:, None, :]),
            axis=-1,
        )
        return E_k, gE_k, lapE_k

    if scan_dets or (n_det * n_sigma * n_sigma * n_a > _ENV_SCAN_ELEM_THRESHOLD):
        _, out = lax.scan(lambda _, xs: (None, _one_det(xs[0], xs[1])), None, (pi_all, sig_all))
        return out
    return jax.vmap(_one_det)(pi_all, sig_all)


def _f1_and_derivs(r, L, atoms, charges=None, include_z=False, lat=None,
                   en_base=None, en_005=None, s1_pre=None, n_up=0, heg_trans_inv=False):
    """Exact closed-form 1-electron features, Jacobian (n_e, 3, c1), and Laplacian."""
    dt = r.dtype
    n_e = r.shape[0]
    if atoms is None and heg_trans_inv:
        spins = jnp.arange(n_e) < n_up
        v_self = jnp.stack([spins.astype(dt), (~spins).astype(dt)], axis=-1)
        return v_self, jnp.zeros((n_e, 3, 2), dtype=dt), jnp.zeros((n_e, 2), dtype=dt)

    if lat is None:
        _, L_inv, L_inv_T, _, _ = _lattice_tensors(L, dt)
    else:
        _, L_inv, L_inv_T, _, _ = lat
    K = _const(2.0 * math.pi, dt) * L_inv
    K_T = K.T
    K_row_sq = jnp.sum(K ** 2, axis=-1)

    s1 = (r @ L_inv_T) if s1_pre is None else s1_pre
    s1 = s1 - jnp.round(s1)
    ang1 = _const(2.0 * math.pi, dt) * s1
    sin1, cos1 = jnp.sin(ang1), jnp.cos(ang1)
    omc1 = 1.0 - cos1
    v_self = jnp.concatenate([sin1, omc1], axis=-1)
    J_self = jnp.concatenate([
        cos1[:, None, :] * K_T[None, :, :],
        sin1[:, None, :] * K_T[None, :, :],
    ], axis=-1)
    L_self = jnp.concatenate([
        -sin1 * K_row_sq[None, :],
        cos1 * K_row_sq[None, :],
    ], axis=-1)
    if atoms is None:
        return v_self, J_self, L_self

    if en_base is None or en_005 is None:
        dr_en = r[:, None, :] - atoms[None, :, :]
        s_en, _, d_sm, g_d, g_d_sq, lap_d = _periodic_metric_dist_and_derivs(dr_en, L, _const(0.05, dt))
        ang_en = 2.0 * jnp.pi * s_en
        sin_en, cos_en = jnp.sin(ang_en), jnp.cos(ang_en)
        omc_en = 1.0 - cos_en
    else:
        _, sin_en, cos_en, omc_en, _, _, _ = en_base
        d_sm, g_d, g_d_sq, lap_d = en_005

    u = jnp.exp(-d_sm)
    g_u = -u[:, :, None] * g_d
    lap_u = u * (g_d_sq - lap_d)

    Z_den = jnp.sum(u, axis=1) + _const(1e-8, dt)
    g_Z = jnp.sum(g_u, axis=1)
    lap_Z = jnp.sum(lap_u, axis=1)

    q_parts = [sin_en, omc_en, d_sm[:, :, None]]
    if include_z:
        z_arr = _normalize_charges(atoms, charges, dt)
        z_norm = z_arr / jnp.maximum(jnp.max(z_arr), _const(1.0, dt))
        n_a = atoms.shape[0]
        q_parts.append(jnp.broadcast_to(z_norm[None, :, None], (n_e, n_a, 1)))

    q = jnp.concatenate(q_parts, axis=-1)
    N_val = jnp.einsum("ia,iac->ic", u, q)
    u_sin = N_val[:, :3]
    u_cos = jnp.einsum("ia,iac->ic", u, cos_en)

    u_Jq_parts = [
        u_cos[:, None, :] * K_T[None, :, :],
        u_sin[:, None, :] * K_T[None, :, :],
        -g_Z[:, :, None],
    ]
    u_Lq_parts = [
        -u_sin * K_row_sq[None, :],
        u_cos * K_row_sq[None, :],
        jnp.sum(u * lap_d, axis=1, keepdims=True),
    ]
    gu_K = g_u @ K_T
    gu_Jq_parts = [
        jnp.sum(gu_K * cos_en, axis=1),
        jnp.sum(gu_K * sin_en, axis=1),
        -jnp.sum(u * g_d_sq, axis=1, keepdims=True),
    ]
    if include_z:
        u_Jq_parts.append(jnp.zeros((n_e, 3, 1), dtype=dt))
        u_Lq_parts.append(jnp.zeros((n_e, 1), dtype=dt))
        gu_Jq_parts.append(jnp.zeros((n_e, 1), dtype=dt))

    u_Jq = jnp.concatenate(u_Jq_parts, axis=-1)
    u_Lq = jnp.concatenate(u_Lq_parts, axis=-1)
    gu_Jq = jnp.concatenate(gu_Jq_parts, axis=-1)

    g_N = jnp.einsum("iab,iac->ibc", g_u, q) + u_Jq
    lap_N = jnp.einsum("ia,iac->ic", lap_u, q) + 2.0 * gu_Jq + u_Lq

    inv_Z = 1.0 / Z_den
    v_en = N_val * inv_Z[:, None]
    J_en = (g_N - g_Z[:, :, None] * v_en[:, None, :]) * inv_Z[:, None, None]
    L_en = (lap_N - v_en * lap_Z[:, None] - 2.0 * jnp.einsum("ibc,ib->ic", J_en, g_Z)) * inv_Z[:, None]

    return (jnp.concatenate([v_self, v_en], axis=-1),
            jnp.concatenate([J_self, J_en], axis=-1),
            jnp.concatenate([L_self, L_en], axis=-1))


def _f2_and_derivs(dr_ee, same_spin, L, lat=None, ee_base=None):
    """Exact closed-form 2-electron features, Jacobian (n_e, n_e, 3, 7), and Laplacian."""
    n_e = same_spin.shape[0]
    dt = same_spin.dtype
    if lat is None:
        _, L_inv, _, _, _ = _lattice_tensors(L, dt)
    else:
        _, L_inv, _, _, _ = lat
    K = _const(2.0 * math.pi, dt) * L_inv
    K_T = K.T
    K_row_sq = jnp.sum(K ** 2, axis=-1)

    if ee_base is None:
        s_ee, _, d_sm, g_d, _, lap_d = _periodic_metric_dist_and_derivs(dr_ee, L, _const(0.04, dt))
        ang = 2.0 * jnp.pi * s_ee
        sin_ee, cos_ee = jnp.sin(ang), jnp.cos(ang)
        omc_ee = 1.0 - cos_ee
    elif len(ee_base) == 8:
        _, sin_ee, cos_ee, omc_ee, _, _, _, (dsq_u, q_u, hlap_u) = ee_base
        i_idx, j_idx = jnp.triu_indices(n_e, 1)
        d_u, g_d_u, _, lap_d_u = _eval_metric_for_eps(dsq_u, q_u, hlap_u, _const(0.04, dt))
        d_sm = jnp.full((n_e, n_e), jnp.sqrt(_const(0.04, dt)), dtype=dt).at[i_idx, j_idx].set(d_u).at[j_idx, i_idx].set(d_u)
        g_d = jnp.zeros((n_e, n_e, 3), dtype=dt).at[i_idx, j_idx].set(g_d_u).at[j_idx, i_idx].set(-g_d_u)
        lap_d = jnp.zeros((n_e, n_e), dtype=dt).at[i_idx, j_idx].set(lap_d_u).at[j_idx, i_idx].set(lap_d_u)
    else:
        _, sin_ee, cos_ee, omc_ee, dsq_ee, q_cart_ee, half_lap_ee = ee_base[:7]
        d_sm, g_d, _, lap_d = _eval_metric_for_eps(dsq_ee, q_cart_ee, half_lap_ee, _const(0.04, dt))
    v_f2 = jnp.concatenate([sin_ee, omc_ee, d_sm[..., None], same_spin[..., None]], axis=-1)

    J_f2 = jnp.concatenate([
        cos_ee[:, :, None, :] * K_T[None, None, :, :],
        sin_ee[:, :, None, :] * K_T[None, None, :, :],
        g_d[:, :, :, None],
    ], axis=-1)
    L_f2 = jnp.concatenate([
        -sin_ee * K_row_sq[None, None, :],
        cos_ee * K_row_sq[None, None, :],
        lap_d[..., None],
    ], axis=-1)
    return v_f2, J_f2, L_f2


def _forward_laplacian_trunk(params, r, L, n_up, atoms=None, charges=None, trunk_dtype=None,
                             lat=None, ee_base=None, en_base=None, en_005=None, s1_pre=None):
    """Pair-sparse analytic Forward-Laplacian trunk for arbitrary depth, width, L, and spin-split."""
    dt = r.dtype if trunk_dtype is None else jnp.dtype(trunk_dtype)
    r_t = r.astype(dt)
    L_t = jnp.asarray(L, dtype=dt)
    atoms_t = None if atoms is None else atoms.astype(dt)
    charges_t = None if charges is None else jnp.asarray(charges, dtype=dt)
    pt = _cast_trunk_params(params, dt)

    n_e = r_t.shape[0]
    n_dn = n_e - n_up
    d1 = pt["w1_in"].shape[-1]
    d2 = pt["w2_in"].shape[-1]
    n_layers = _infer_n_layers(params)
    spin_split = _is_spin_split(params)
    include_z = _has_z_feature(params, atoms is not None)
    heg_ti = _is_heg_trans_inv(params, atoms is not None)

    inv_ne = _const(1.0 / n_e, dt)
    inv_up = _const(1.0 / max(n_up, 1), dt)
    inv_dn = _const(1.0 / max(n_dn, 1), dt)
    zero = jnp.zeros((), dt)
    diag_idx = jnp.arange(n_e)

    v_f1, J_f1, L_f1 = _f1_and_derivs(
        r_t, L_t, atoms_t, charges=charges_t, include_z=include_z,
        lat=lat, en_base=en_base, en_005=en_005, s1_pre=s1_pre,
        n_up=n_up, heg_trans_inv=heg_ti,
    )
    dr_ee = (r_t[:, None, :] - r_t[None, :]) if ee_base is None else None
    spins = jnp.arange(n_e) < n_up
    same_spin = (spins[:, None] == spins[None, :]).astype(dt)
    v_f2, J_f2, L_f2 = _f2_and_derivs(dr_ee, same_spin, L_t, lat=lat, ee_base=ee_base)

    vh1 = jnp.tanh(v_f1 @ pt["w1_in"] + pt["b1_in"])
    t1_p = 1.0 - vh1 ** 2
    t1_pp = -2.0 * vh1 * t1_p
    J_a1 = J_f1 @ pt["w1_in"]
    J_h1_loc = t1_p[:, None, :] * J_a1
    lap_h1 = t1_p * (L_f1 @ pt["w1_in"]) + t1_pp * jnp.sum(J_a1 ** 2, axis=-2)

    vh2 = jnp.tanh(v_f2 @ pt["w2_in"] + pt["b2_in"])
    t2_p = 1.0 - vh2 ** 2
    t2_pp = -2.0 * vh2 * t2_p
    w2_in_7 = pt["w2_in"][:7]
    J_a2 = J_f2 @ w2_in_7
    J_h2 = (t2_p[:, :, None, :] * J_a2).at[diag_idx, diag_idx].set(zero)
    L_h2 = (t2_p * (L_f2 @ w2_in_7) + t2_pp * jnp.sum(J_a2 ** 2, axis=-2)).at[diag_idx, diag_idx].set(zero)

    grad_h1 = None
    for idx in range(n_layers):
        lnum = idx + 1
        w1 = pt[f"w1_l{lnum}"]
        b1 = pt[f"b1_l{lnum}"]

        if not spin_split:
            w_self = w1[:d1]
            w_h1m = w1[d1:2 * d1]
            w_h2m = w1[2 * d1:]
            w_h2m_neg = (-inv_ne) * w_h2m

            vh1_m_1d = jnp.mean(vh1, axis=0)
            lh1_m_1d = jnp.mean(lap_h1, axis=0)
            vh2_m = jnp.mean(vh2, axis=1)
            lh2_m = (2.0 * inv_ne) * jnp.sum(L_h2, axis=1)

            z_lin = vh1 @ w_self + vh2_m @ w_h2m + (vh1_m_1d @ w_h1m + b1)[None, :]
            l_lin = lap_h1 @ w_self + lh2_m @ w_h2m + (lh1_m_1d @ w_h1m)[None, :]
            res1 = jnp.tanh(z_lin)
            tz_p = 1.0 - res1 ** 2
            tz_pp = -2.0 * res1 * tz_p

            off_h2 = J_h2 @ w_h2m_neg
            diag_h2 = jnp.sum(J_h2, axis=1) @ (inv_ne * w_h2m)
            if idx == 0:
                gz_diag = J_h1_loc @ w_self + diag_h2
                gz_h1m = J_h1_loc @ (inv_ne * w_h1m)
                gz = (gz_h1m[None, :, :, :] + off_h2).at[diag_idx, diag_idx].add(gz_diag)
                grad_h1 = (tz_p[:, None, None, :] * gz).at[diag_idx, diag_idx].add(J_h1_loc)
            else:
                gh1_m_vec = jnp.mean(grad_h1, axis=0)
                gz_self = grad_h1 @ w_self
                gz_h1m = gh1_m_vec @ w_h1m
                gz = (gz_self + gz_h1m[None, :, :, :] + off_h2).at[diag_idx, diag_idx].add(diag_h2)
                grad_h1 = grad_h1 + tz_p[:, None, None, :] * gz
        else:
            w_self = w1[:d1]
            w_h1u = w1[d1:2 * d1]
            w_h1d = w1[2 * d1:3 * d1]
            w_h2u = w1[3 * d1:3 * d1 + d2]
            w_h2d = w1[3 * d1 + d2:]
            w_h2u_pos = inv_up * w_h2u
            w_h2d_pos = inv_dn * w_h2d

            if n_up > 0:
                vh1_u_1d = jnp.mean(vh1[:n_up], axis=0)
                lh1_u_1d = jnp.mean(lap_h1[:n_up], axis=0)
                vh2_u = jnp.mean(vh2[:, :n_up], axis=1)
                lh2_u = (2.0 * inv_up) * jnp.sum(L_h2[:, :n_up], axis=1)
                J_h2_u = J_h2[:, :n_up]
                diag_h2_u = jnp.sum(J_h2_u, axis=1) @ w_h2u_pos
            else:
                vh1_u_1d = jnp.zeros((d1,), dtype=dt)
                lh1_u_1d = jnp.zeros((d1,), dtype=dt)
                vh2_u = jnp.zeros((n_e, d2), dtype=dt)
                lh2_u = jnp.zeros((n_e, d2), dtype=dt)
                J_h2_u = J_h2[:, :0]
                diag_h2_u = jnp.zeros((n_e, 3, d1), dtype=dt)

            if n_dn > 0:
                vh1_d_1d = jnp.mean(vh1[n_up:], axis=0)
                lh1_d_1d = jnp.mean(lap_h1[n_up:], axis=0)
                vh2_d = jnp.mean(vh2[:, n_up:], axis=1)
                lh2_d = (2.0 * inv_dn) * jnp.sum(L_h2[:, n_up:], axis=1)
                J_h2_d = J_h2[:, n_up:]
                diag_h2_d = jnp.sum(J_h2_d, axis=1) @ w_h2d_pos
            else:
                vh1_d_1d = jnp.zeros((d1,), dtype=dt)
                lh1_d_1d = jnp.zeros((d1,), dtype=dt)
                vh2_d = jnp.zeros((n_e, d2), dtype=dt)
                lh2_d = jnp.zeros((n_e, d2), dtype=dt)
                J_h2_d = J_h2[:, n_up:]
                diag_h2_d = jnp.zeros((n_e, 3, d1), dtype=dt)

            z_lin = (vh1 @ w_self + vh2_u @ w_h2u + vh2_d @ w_h2d
                     + (vh1_u_1d @ w_h1u + vh1_d_1d @ w_h1d + b1)[None, :])
            l_lin = (lap_h1 @ w_self + lh2_u @ w_h2u + lh2_d @ w_h2d
                     + (lh1_u_1d @ w_h1u + lh1_d_1d @ w_h1d)[None, :])
            res1 = jnp.tanh(z_lin)
            tz_p = 1.0 - res1 ** 2
            tz_pp = -2.0 * res1 * tz_p
            diag_h2 = diag_h2_u + diag_h2_d

            if idx == 0:
                gz_diag = J_h1_loc @ w_self + diag_h2
                off_parts = []
                if n_up > 0:
                    gz_h1u = J_h1_loc[:n_up] @ (inv_up * w_h1u)
                    off_parts.append(gz_h1u[None, :, :, :] - J_h2_u @ w_h2u_pos)
                if n_dn > 0:
                    gz_h1d = J_h1_loc[n_up:] @ (inv_dn * w_h1d)
                    off_parts.append(gz_h1d[None, :, :, :] - J_h2_d @ w_h2d_pos)
                off_all = off_parts[0] if len(off_parts) == 1 else jnp.concatenate(off_parts, axis=1)
                gz = off_all.at[diag_idx, diag_idx].add(gz_diag)
                grad_h1 = (tz_p[:, None, None, :] * gz).at[diag_idx, diag_idx].add(J_h1_loc)
            else:
                gh1_m = jnp.zeros((n_e, 3, d1), dtype=dt)
                if n_up > 0:
                    gh1_m = gh1_m + jnp.mean(grad_h1[:n_up], axis=0) @ w_h1u
                if n_dn > 0:
                    gh1_m = gh1_m + jnp.mean(grad_h1[n_up:], axis=0) @ w_h1d
                off_parts = []
                if n_up > 0:
                    off_parts.append(gh1_m[:n_up][None, :, :, :] - J_h2_u @ w_h2u_pos)
                if n_dn > 0:
                    off_parts.append(gh1_m[n_up:][None, :, :, :] - J_h2_d @ w_h2d_pos)
                off_all = off_parts[0] if len(off_parts) == 1 else jnp.concatenate(off_parts, axis=1)
                gz_self = (grad_h1 @ w_self).at[diag_idx, diag_idx].add(diag_h2)
                gz = gz_self + off_all
                grad_h1 = grad_h1 + tz_p[:, None, None, :] * gz

        vh1 = vh1 + res1
        lap_h1 = lap_h1 + tz_p * l_lin + tz_pp * jnp.sum(gz * gz, axis=(1, 2))

        if idx < n_layers - 1:
            w2 = pt[f"w2_l{lnum}"]
            b2 = pt[f"b2_l{lnum}"]
            res2 = jnp.tanh(vh2 @ w2 + b2)
            ta2_p = 1.0 - res2 ** 2
            ta2_pp = -2.0 * res2 * ta2_p
            Ja2 = J_h2 @ w2
            vh2 = vh2 + res2
            J_h2 = J_h2 + ta2_p[:, :, None, :] * Ja2
            L_h2 = L_h2 + ta2_p * (L_h2 @ w2) + ta2_pp * jnp.sum(Ja2 ** 2, axis=-2)

    return vh1, grad_h1, lap_h1


def _empty_spin_bloch_result(n_det, n_e, dt, cdt):
    return (
        jnp.zeros((n_det,), dtype=dt),
        jnp.ones((n_det,), dtype=cdt),
        jnp.zeros((n_det, 3 * n_e), dtype=cdt),
        jnp.zeros((n_det,), dtype=cdt),
    )


def _per_orb_cross_lap(T_inv_T, M, phase, gE, lapE, grad_h1, idx_s, bf, kv, orb_c, dt, cdt, scan_dets):
    """Compute tr(T^{-1} [MP * lapE + 2 grad(MP) . grad(E)]) for per-orbital envelopes."""
    MP = M * phase[None, :, :]
    tr_lap_E = jnp.sum(T_inv_T * MP * lapE.astype(cdt), axis=(1, 2))
    gh_self = grad_h1[idx_s, idx_s].astype(dt)  # (n_sigma, 3, d1)
    gre_self = jnp.einsum("iad,db->iab", gh_self, bf) + jnp.eye(3, dtype=dt)[None, :, :]
    gtheta_self = jnp.einsum("iab,jb->ija", gre_self, kv)  # (n_sigma, n_sigma, 3)
    gh_self_c = gh_self.astype(cdt)
    two = _const(2.0, dt)
    if scan_dets:
        def _cross_ae_body(_, xs):
            pinv_k, orb_k, M_k, gE_k = xs
            gM_k = jnp.einsum("iad,jd->ija", gh_self_c, orb_k)
            gA_k = phase[:, :, None] * (gM_k + 1j * M_k[:, :, None] * gtheta_self)
            return None, two * jnp.sum(pinv_k[:, :, None] * gA_k * gE_k.astype(cdt))

        _, tr_cross_AE = lax.scan(_cross_ae_body, None, (T_inv_T, orb_c, M, gE))
    else:
        gM_self = jnp.einsum("iad,kjd->kija", gh_self_c, orb_c)
        gA_self = phase[None, :, :, None] * (gM_self + 1j * M[:, :, :, None] * gtheta_self[None, :, :, :])
        tr_cross_AE = two * jnp.sum(T_inv_T[:, :, :, None] * gA_self * gE.astype(cdt), axis=(1, 2, 3))
    return tr_lap_E + tr_cross_AE


def _spin_bloch_derivs_left_tiled(r, h1, grad_h1, lap_h1, orb_re, orb_im, bf_shift, kvecs,
                                  v_env, grad_env, lap_env, offset, n_sigma, has_atoms,
                                  phys_dtype=None, coord_block_size=None, scan_dets=False,
                                  per_orbital_env=False):
    """Exact complex LU Jacobi trace via zero-transpose left-contracted coordinate tiling."""
    n_e = r.shape[0]
    n_coords = 3 * n_e
    n_det = orb_re.shape[0]
    d1 = h1.shape[-1]
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    cdt = cplx_of(dt)
    if int(n_sigma) == 0:
        return _empty_spin_bloch_result(n_det, n_e, dt, cdt)

    idx_s = jnp.arange(offset, offset + n_sigma)
    h_s = h1[idx_s].astype(dt)
    lh_s = lap_h1[idx_s].astype(dt)
    r_s = r[idx_s].astype(dt)
    kv = kvecs.astype(dt)
    bf = bf_shift.astype(dt)
    orb_re_dt = orb_re.astype(dt)
    orb_im_dt = orb_im.astype(dt)

    M_re = _const(1.0, dt) + jnp.einsum("id,kjd->kij", h_s, orb_re_dt)
    M_im = jnp.einsum("id,kjd->kij", h_s, orb_im_dt)
    M = lax.complex(M_re, M_im).astype(cdt)

    lap_M_re = jnp.einsum("id,kjd->kij", lh_s, orb_re_dt)
    lap_M_im = jnp.einsum("id,kjd->kij", lh_s, orb_im_dt)
    lap_M = lax.complex(lap_M_re, lap_M_im).astype(cdt)

    r_eff = r_s + h_s @ bf
    lap_r_eff = lh_s @ bf
    theta = r_eff @ kv.T
    P_re = jnp.cos(theta)
    P_im = jnp.sin(theta)
    phase = lax.complex(P_re, P_im).astype(cdt)
    lap_theta = lap_r_eff @ kv.T
    MP = M * phase[None, :, :]
    if per_orbital_env:
        E = v_env.astype(dt)
        gE = grad_env.astype(dt)
        lapE = lap_env.astype(dt)
        T = MP * E.astype(cdt)
        env_s = genv_s = lenv_s = None
    else:
        E = gE = lapE = None
        T = MP
        if has_atoms:
            env_s = v_env[idx_s].astype(dt)
            genv_s = grad_env[idx_s].astype(dt)
            lenv_s = lap_env[idx_s].astype(dt)
        else:
            env_s = genv_s = lenv_s = None

    lu_all, piv_all = jax.vmap(jax.scipy.linalg.lu_factor)(T)
    diag_u = jnp.diagonal(lu_all, axis1=-2, axis2=-1)
    n_swaps = jnp.sum(piv_all != jnp.arange(n_sigma)[None, :], axis=-1)
    parity = jnp.where((n_swaps & 1) == 1, _const(-1.0, dt), _const(1.0, dt))
    abs_u = jnp.abs(diag_u)
    eps_u = _const(1e-30 if jnp.finfo(dt).bits >= 64 else 1e-20, dt)
    is_zero_u = abs_u <= eps_u
    is_sing = jnp.any(is_zero_u, axis=-1)
    safe_abs_u = jnp.where(is_zero_u, _const(1.0, dt), abs_u)
    logabs_T = jnp.where(is_sing, _const(-jnp.inf, dt), jnp.sum(jnp.log(safe_abs_u), axis=-1))
    safe_phase_u = jnp.where(is_zero_u, jnp.ones((), dtype=cdt), (diag_u / safe_abs_u).astype(cdt))
    sign_T = jnp.where(
        is_sing,
        jnp.zeros((), dtype=cdt),
        jnp.prod(safe_phase_u, axis=-1) * parity.astype(cdt),
    )
    if has_atoms and not per_orbital_env:
        log_env_sum = jnp.sum(jnp.log(env_s))
        logabs_T = jnp.where(is_sing, _const(-jnp.inf, dt), logabs_T + log_env_sum)

    eye_s = jnp.eye(n_sigma, dtype=cdt)
    piv_id = jnp.arange(n_sigma, dtype=piv_all.dtype)
    lu_safe = jnp.where(is_sing[:, None, None], eye_s[None, :, :], lu_all)
    piv_safe = jnp.where(is_sing[:, None], piv_id[None, :], piv_all)
    T_inv = jax.vmap(
        lambda lu_k, piv_k: jax.scipy.linalg.lu_solve((lu_k, piv_k), eye_s)
    )(lu_safe, piv_safe)

    C_b = _resolve_coord_block_size(n_coords, coord_block_size=coord_block_size)
    n_blocks = (n_coords + C_b - 1) // C_b
    n_pad = n_blocks * C_b
    pad_len = n_pad - n_coords

    gh_raw = grad_h1[idx_s].reshape(n_sigma, n_coords, d1)
    if pad_len > 0:
        gh_raw = jnp.pad(gh_raw, ((0, 0), (0, pad_len), (0, 0)))
    gh_blks = gh_raw.reshape(n_sigma, n_blocks, C_b, d1).transpose(1, 3, 0, 2)

    coord_idx = jnp.arange(n_pad)
    valid_blks = (coord_idx < n_coords).reshape(n_blocks, C_b)
    cm_blks = (coord_idx // 3).reshape(n_blocks, C_b)
    ca_blks = (coord_idx % 3).reshape(n_blocks, C_b)
    arange3 = jnp.arange(3)
    bf_T = bf.T
    diag_s = jnp.arange(n_sigma)

    P_re_T = P_re.T[None, :, :, None]
    P_im_T = P_im.T[None, :, :, None]
    T_re_T = jnp.swapaxes(jnp.real(T), -1, -2)[:, :, :, None]
    T_im_T = jnp.swapaxes(jnp.imag(T), -1, -2)[:, :, :, None]
    T_inv_T = jnp.swapaxes(T_inv, -1, -2)

    if per_orbital_env:
        E_T = jnp.swapaxes(E, -1, -2)[:, :, :, None]
        EP_re_T = E_T * P_re_T
        EP_im_T = E_T * P_im_T
        MP_re_T = jnp.swapaxes(jnp.real(MP), -1, -2)[:, :, :, None]
        MP_im_T = jnp.swapaxes(jnp.imag(MP), -1, -2)[:, :, :, None]
        gE_T = jnp.swapaxes(gE, 1, 2)  # (n_det, n_sig_o, n_sig_e, 3)
    else:
        EP_re_T = P_re_T
        EP_im_T = P_im_T
        MP_re_T = MP_im_T = gE_T = None

    if scan_dets:
        EP_re_T_det = EP_re_T if per_orbital_env else jnp.broadcast_to(EP_re_T, (n_det,) + EP_re_T.shape[1:])
        EP_im_T_det = EP_im_T if per_orbital_env else jnp.broadcast_to(EP_im_T, (n_det,) + EP_im_T.shape[1:])
        W_ri_det = jnp.stack([orb_re_dt, orb_im_dt], axis=1).reshape(n_det, 2 * n_sigma, d1)
    else:
        W_ri_left = jnp.stack([orb_re_dt, orb_im_dt], axis=0).reshape(2 * n_det * n_sigma, d1)

    def _prep_gre(gh_b_raw, cm_b, ca_b, val_b):
        gh_b = gh_b_raw.astype(dt)
        is_self = (idx_s[:, None] == cm_b[None, :]) & val_b[None, :]
        eye_a = (arange3[:, None] == ca_b[None, :]).astype(dt)
        self_dir = eye_a[:, None, :] * is_self[None, :, :].astype(dt)
        gre_b = (bf_T @ gh_b.reshape(d1, n_sigma * C_b)).reshape(3, n_sigma, C_b) + self_dir
        return gh_b, gre_b, self_dir

    def _eval_block(gh_b, gre_b, self_dir):
        gh_2d = gh_b.reshape(d1, n_sigma * C_b)
        dtheta = (kv @ gre_b.reshape(3, n_sigma * C_b)).reshape(n_sigma, n_sigma, C_b)

        if scan_dets:
            def _det_body(_, det_xs):
                if per_orbital_env:
                    W_k, T_inv_T_k, T_re_T_k, T_im_T_k, EP_re_k, EP_im_k, MP_re_k, MP_im_k, gE_T_k = det_xs
                    dE_T_k = jnp.einsum("jia,aib->jib", gE_T_k, self_dir)
                else:
                    W_k, T_inv_T_k, T_re_T_k, T_im_T_k, EP_re_k, EP_im_k = det_xs
                dM_ri_k = (W_k @ gh_2d).reshape(2, n_sigma, n_sigma, C_b)
                dT_re_k = EP_re_k * dM_ri_k[0] - EP_im_k * dM_ri_k[1] - T_im_T_k * dtheta
                dT_im_k = EP_re_k * dM_ri_k[1] + EP_im_k * dM_ri_k[0] + T_re_T_k * dtheta
                if per_orbital_env:
                    dT_re_k = dT_re_k + MP_re_k * dE_T_k
                    dT_im_k = dT_im_k + MP_im_k * dE_T_k
                dT_c_k = lax.complex(dT_re_k, dT_im_k).astype(cdt).reshape(n_sigma, n_sigma * C_b)
                B_T_k = (T_inv_T_k @ dT_c_k).reshape(n_sigma, n_sigma, C_b)
                g_k = jnp.sum(B_T_k[diag_s, diag_s, :], axis=0)
                tr_k = jnp.sum(B_T_k * jnp.swapaxes(B_T_k, 0, 1))
                return None, (g_k, tr_k)

            xs = (W_ri_det, T_inv_T, T_re_T, T_im_T, EP_re_T_det, EP_im_T_det)
            if per_orbital_env:
                xs = xs + (MP_re_T, MP_im_T, gE_T)
            _, (g_c, tr_c) = lax.scan(_det_body, None, xs)
            return g_c, tr_c

        dM_ri = (W_ri_left @ gh_2d).reshape(2, n_det, n_sigma, n_sigma, C_b)
        dT_re = EP_re_T * dM_ri[0] - EP_im_T * dM_ri[1] - T_im_T * dtheta[None, :, :, :]
        dT_im = EP_re_T * dM_ri[1] + EP_im_T * dM_ri[0] + T_re_T * dtheta[None, :, :, :]
        if per_orbital_env:
            dE_T = jnp.einsum("kjia,aib->kjib", gE_T, self_dir)
            dT_re = dT_re + MP_re_T * dE_T
            dT_im = dT_im + MP_im_T * dE_T
        dT_c = lax.complex(dT_re, dT_im).astype(cdt).reshape(n_det, n_sigma, n_sigma * C_b)

        B_T = jnp.matmul(T_inv_T, dT_c).reshape(n_det, n_sigma, n_sigma, C_b)
        g_c = jnp.sum(B_T[:, diag_s, diag_s, :], axis=1)
        tr_c = jnp.sum(B_T * jnp.swapaxes(B_T, 1, 2), axis=(1, 2, 3))
        return g_c, tr_c

    if n_blocks == 1:
        gh_b, gre_b, self_dir = _prep_gre(gh_blks[0], cm_blks[0], ca_blks[0], valid_blks[0])
        G_ibb = jnp.einsum("bic,aic->iba", gre_b, gre_b)
        C_ibd = jnp.einsum("bic,dic->ibd", gre_b, gh_b)
        g_blk, tr_BT2 = _eval_block(gh_b, gre_b, self_dir)
        grad_logdet_T = g_blk[:, :n_coords]
    else:
        def _scan_body(acc, xs):
            tr_acc, G_acc, C_acc = acc
            gh_b_raw, cm_b, ca_b, val_b = xs
            gh_b, gre_b, self_dir = _prep_gre(gh_b_raw, cm_b, ca_b, val_b)
            G_b = jnp.einsum("bic,aic->iba", gre_b, gre_b)
            C_b_loc = jnp.einsum("bic,dic->ibd", gre_b, gh_b)
            g_b, tr_b = _eval_block(gh_b, gre_b, self_dir)
            return (tr_acc + tr_b, G_acc + G_b, C_acc + C_b_loc), g_b

        init_acc = (
            jnp.zeros((n_det,), dtype=cdt),
            jnp.zeros((n_sigma, 3, 3), dtype=dt),
            jnp.zeros((n_sigma, 3, d1), dtype=dt),
        )
        (tr_BT2, G_ibb, C_ibd), g_blks = lax.scan(
            _scan_body, init_acc, (gh_blks, cm_blks, ca_blks, valid_blks)
        )
        grad_logdet_T = g_blks.transpose(1, 0, 2).reshape(n_det, n_pad)[:, :n_coords]

    grad_sq_theta = jnp.einsum("iba,jb,ja->ij", G_ibb, kv, kv)
    orb_c = lax.complex(orb_re_dt, orb_im_dt).astype(cdt)
    if per_orbital_env:
        P_inv_phase = T_inv_T * (E.astype(cdt) * phase[None, :, :])
    else:
        P_inv_phase = T_inv_T * phase[None, :, :]
    CK_ijd = jnp.einsum("ibd,jb->ijd", C_ibd, kv)
    if scan_dets:
        def _cross_body(_, xs):
            pinv_k, orb_k = xs
            pc_jd = jnp.einsum("ij,ijd->jd", pinv_k, CK_ijd)
            return None, jnp.sum(pc_jd * orb_k)

        _, tr_cross = lax.scan(_cross_body, None, (P_inv_phase, orb_c))
    else:
        PC_kjd = jnp.einsum("kij,ijd->kjd", P_inv_phase, CK_ijd)
        tr_cross = jnp.sum(PC_kjd * orb_c, axis=(1, 2))
    lap_T_nop = lap_M + M * (1j * lap_theta - grad_sq_theta)[None, :, :]
    tr_lap_T = jnp.sum(P_inv_phase * lap_T_nop, axis=(1, 2)) + (_const(2.0, dt) * 1j) * tr_cross
    if per_orbital_env:
        tr_lap_T = tr_lap_T + _per_orb_cross_lap(
            T_inv_T, M, phase, gE, lapE, grad_h1, idx_s, bf, kv, orb_c, dt, cdt, scan_dets
        )
    lap_logdet = tr_lap_T - tr_BT2

    if has_atoms and not per_orbital_env:
        inv_env = _const(1.0, dt) / env_s
        g_log_env = genv_s * inv_env[:, None]
        g_env_pad = jnp.zeros((n_e, 3), dtype=dt).at[offset:offset + n_sigma].set(g_log_env)
        grad_logdet = grad_logdet_T + g_env_pad.reshape(n_coords)[None, :]
        lap_log_env = jnp.sum(lenv_s * inv_env - jnp.sum(g_log_env ** 2, axis=-1))
        lap_logdet = lap_logdet + lap_log_env
    else:
        grad_logdet = grad_logdet_T

    return logabs_T, sign_T, grad_logdet, lap_logdet


def _spin_bloch_derivs(r, h1, grad_h1, lap_h1, orb_re, orb_im, bf_shift, kvecs,
                       v_env, grad_env, lap_env, offset, n_sigma, has_atoms,
                       phys_dtype=None, coord_block_size=None, scan_dets=False,
                       bloch_strategy="auto", per_orbital_env=False):
    """Exact complex LU Jacobi trace with adaptive left-tiled / unblocked dispatch."""
    n_e = r.shape[0]
    n_coords = 3 * n_e
    n_det = orb_re.shape[0]
    d1 = h1.shape[-1]
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    cdt = cplx_of(dt)
    if int(n_sigma) == 0:
        return _empty_spin_bloch_result(n_det, n_e, dt, cdt)

    strategy = _select_bloch_strategy(
        n_e, n_sigma, n_det, d1, dt, bloch_strategy=bloch_strategy, scan_dets=scan_dets
    )
    if strategy == "left_tiled":
        return _spin_bloch_derivs_left_tiled(
            r, h1, grad_h1, lap_h1, orb_re, orb_im, bf_shift, kvecs,
            v_env, grad_env, lap_env, offset, n_sigma, has_atoms,
            phys_dtype=dt, coord_block_size=coord_block_size, scan_dets=scan_dets,
            per_orbital_env=per_orbital_env,
        )

    idx_s = jnp.arange(offset, offset + n_sigma)
    h_s = h1[idx_s].astype(dt)
    lh_s = lap_h1[idx_s].astype(dt)
    r_s = r[idx_s].astype(dt)
    kv = kvecs.astype(dt)
    bf = bf_shift.astype(dt)
    orb_re_dt = orb_re.astype(dt)
    orb_im_dt = orb_im.astype(dt)

    M_re = _const(1.0, dt) + jnp.einsum("id,kjd->kij", h_s, orb_re_dt)
    M_im = jnp.einsum("id,kjd->kij", h_s, orb_im_dt)
    M = (M_re + 1j * M_im).astype(cdt)

    lap_M_re = jnp.einsum("id,kjd->kij", lh_s, orb_re_dt)
    lap_M_im = jnp.einsum("id,kjd->kij", lh_s, orb_im_dt)
    lap_M = (lap_M_re + 1j * lap_M_im).astype(cdt)

    r_eff = r_s + h_s @ bf
    lap_r_eff = lh_s @ bf
    theta = r_eff @ kv.T
    phase = (jnp.cos(theta) + 1j * jnp.sin(theta)).astype(cdt)
    lap_theta = lap_r_eff @ kv.T
    MP = M * phase[None, :, :]
    if per_orbital_env:
        E = v_env.astype(dt)
        gE = grad_env.astype(dt)
        lapE = lap_env.astype(dt)
        T = MP * E.astype(cdt)
        env_s = genv_s = lenv_s = None
    else:
        E = gE = lapE = None
        T = MP
        if has_atoms:
            env_s = v_env[idx_s].astype(dt)
            genv_s = grad_env[idx_s].astype(dt)
            lenv_s = lap_env[idx_s].astype(dt)
        else:
            env_s = genv_s = lenv_s = None

    lu_all, piv_all = jax.vmap(jax.scipy.linalg.lu_factor)(T)
    diag_u = jnp.diagonal(lu_all, axis1=-2, axis2=-1)
    n_swaps = jnp.sum(piv_all != jnp.arange(n_sigma)[None, :], axis=-1)
    parity = jnp.where((n_swaps & 1) == 1, _const(-1.0, dt), _const(1.0, dt))
    abs_u = jnp.abs(diag_u)
    eps_u = _const(1e-30 if jnp.finfo(dt).bits >= 64 else 1e-20, dt)
    is_zero_u = abs_u <= eps_u
    is_sing = jnp.any(is_zero_u, axis=-1)
    safe_abs_u = jnp.where(is_zero_u, _const(1.0, dt), abs_u)
    logabs_T = jnp.where(is_sing, _const(-jnp.inf, dt), jnp.sum(jnp.log(safe_abs_u), axis=-1))
    safe_phase_u = jnp.where(is_zero_u, jnp.ones((), dtype=cdt), (diag_u / safe_abs_u).astype(cdt))
    sign_T = jnp.where(
        is_sing,
        jnp.zeros((), dtype=cdt),
        jnp.prod(safe_phase_u, axis=-1) * parity.astype(cdt),
    )
    if has_atoms and not per_orbital_env:
        log_env_sum = jnp.sum(jnp.log(env_s))
        logabs_T = jnp.where(is_sing, _const(-jnp.inf, dt), logabs_T + log_env_sum)

    eye_s = jnp.eye(n_sigma, dtype=cdt)
    piv_id = jnp.arange(n_sigma, dtype=piv_all.dtype)
    lu_safe = jnp.where(is_sing[:, None, None], eye_s[None, :, :], lu_all)
    piv_safe = jnp.where(is_sing[:, None], piv_id[None, :], piv_all)
    T_inv = jax.vmap(
        lambda lu_k, piv_k: jax.scipy.linalg.lu_solve((lu_k, piv_k), eye_s)
    )(lu_safe, piv_safe)

    diag_s = jnp.arange(n_sigma)
    gh_p = grad_h1[idx_s].reshape(n_sigma, n_coords, h1.shape[-1]).astype(dt)
    grad_r_eff = (
        (gh_p @ bf)
        .reshape(n_sigma, n_e, 3, 3)
        .at[diag_s, idx_s]
        .add(jnp.eye(3, dtype=dt))
        .reshape(n_sigma, n_coords, 3)
    )
    G_ibb = jnp.einsum("icb,ica->iba", grad_r_eff, grad_r_eff)
    grad_sq_theta = jnp.einsum("iba,jb,ja->ij", G_ibb, kv, kv)

    orb_c = (orb_re_dt + 1j * orb_im_dt).astype(cdt)
    if per_orbital_env:
        Q_kijp = (E.astype(cdt) * phase[None, :, :])[:, :, :, None] * T_inv[:, None, :, :]
    else:
        Q_kijp = phase[None, :, :, None] * T_inv[:, None, :, :]
    U_ikpd = jnp.einsum("kijp,kjd->ikpd", Q_kijp, orb_c)
    TK_kjpb = T_inv[:, :, :, None] * (1j * kv[None, :, None, :])
    V_ikpb = jnp.einsum("kij,kjpb->ikpb", T, TK_kjpb)

    U_aug = jnp.concatenate([U_ikpd, V_ikpb], axis=-1)
    X_icf = jnp.concatenate([gh_p, grad_r_eff], axis=-1)
    n_f = X_icf.shape[-1]
    U_ri = jnp.stack([jnp.real(U_aug), jnp.imag(U_aug)], axis=1).reshape(n_sigma, 2 * n_det * n_sigma, n_f)
    B_ri = (U_ri @ jnp.swapaxes(X_icf, -1, -2)).reshape(n_sigma, 2, n_det, n_sigma, n_coords)
    B_re = B_ri[:, 0]
    B_im = B_ri[:, 1]
    if per_orbital_env:
        B_env = jnp.einsum("kija,kjp->ikpa", MP[:, :, :, None] * gE.astype(cdt), T_inv)
        # Scatter on adjacent (i_sig, e_idx) axes to preserve axis order
        B_re = (
            B_re.reshape(n_sigma, n_det, n_sigma, n_e, 3)
            .transpose(0, 3, 4, 1, 2)
            .at[diag_s, idx_s]
            .add(jnp.real(B_env).transpose(0, 3, 1, 2))
            .transpose(0, 3, 4, 1, 2)
            .reshape(n_sigma, n_det, n_sigma, n_coords)
        )
        B_im = (
            B_im.reshape(n_sigma, n_det, n_sigma, n_e, 3)
            .transpose(0, 3, 4, 1, 2)
            .at[diag_s, idx_s]
            .add(jnp.imag(B_env).transpose(0, 3, 1, 2))
            .transpose(0, 3, 4, 1, 2)
            .reshape(n_sigma, n_det, n_sigma, n_coords)
        )

    grad_logdet_T = (
        jnp.sum(B_re[diag_s, :, diag_s, :], axis=0)
        + 1j * jnp.sum(B_im[diag_s, :, diag_s, :], axis=0)
    ).astype(cdt)

    tr_BT2_re = jnp.einsum("ikpc,pkic->k", B_re, B_re) - jnp.einsum("ikpc,pkic->k", B_im, B_im)
    tr_BT2_im = _const(2.0, dt) * jnp.einsum("ikpc,pkic->k", B_re, B_im)
    tr_BT2 = (tr_BT2_re + 1j * tr_BT2_im).astype(cdt)

    T_inv_T = jnp.swapaxes(T_inv, -1, -2)
    if per_orbital_env:
        P_inv_phase = T_inv_T * (E.astype(cdt) * phase[None, :, :])
    else:
        P_inv_phase = T_inv_T * phase[None, :, :]
    C_ibd = jnp.einsum("icb,icd->ibd", grad_r_eff, gh_p)
    CK_ijd = jnp.einsum("ibd,jb->ijd", C_ibd, kv)
    PC_kjd = jnp.einsum("kij,ijd->kjd", P_inv_phase, CK_ijd)
    tr_cross = jnp.sum(PC_kjd * orb_c, axis=(1, 2))
    lap_T_nop = lap_M + M * (1j * lap_theta - grad_sq_theta)[None, :, :]
    tr_lap_T = jnp.sum(P_inv_phase * lap_T_nop, axis=(1, 2)) + (_const(2.0, dt) * 1j) * tr_cross
    if per_orbital_env:
        tr_lap_T = tr_lap_T + _per_orb_cross_lap(
            T_inv_T, M, phase, gE, lapE, grad_h1, idx_s, bf, kv, orb_c, dt, cdt, False
        )
    lap_logdet = tr_lap_T - tr_BT2

    if has_atoms and not per_orbital_env:
        inv_env = _const(1.0, dt) / env_s
        g_log_env = genv_s * inv_env[:, None]
        g_env_pad = jnp.zeros((n_e, 3), dtype=dt).at[offset:offset + n_sigma].set(g_log_env)
        grad_logdet = grad_logdet_T + g_env_pad.reshape(n_coords)[None, :]
        lap_log_env = jnp.sum(lenv_s * inv_env - jnp.sum(g_log_env ** 2, axis=-1))
        lap_logdet = lap_logdet + lap_log_env
    else:
        grad_logdet = grad_logdet_T

    return logabs_T, sign_T, grad_logdet, lap_logdet


def analytical_ke(params, r, kvecs_up, kvecs_dn, L, n_up, atoms=None,
                  trunk_dtype=None, phys_dtype=None, coord_block_size=None,
                  scan_dets=False, charges=None, lat_pre=None,
                  ee_base_pre=None, en_base_pre=None, bloch_strategy="auto"):
    n_e = r.shape[0]
    n_dn = n_e - n_up
    pdt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    tdt = pdt if trunk_dtype is None else jnp.dtype(trunk_dtype)
    cdt = cplx_of(pdt)
    has_atoms = atoms is not None
    per_orb = bool(has_atoms and _is_per_orbital_env(params))

    r_p = r.astype(pdt)
    L_p = jnp.asarray(L, dtype=pdt)
    lat_p = _lattice_tensors(L_p, pdt) if lat_pre is None else lat_pre
    _, L_inv_p, L_inv_T_p, M_p, G_p = lat_p
    MG_p = M_p * G_p
    G_diag_p = jnp.diag(G_p)

    ee_base_p = _periodic_metric_base_ee_sym(r_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p) if ee_base_pre is None else ee_base_pre
    if has_atoms:
        if en_base_pre is None:
            atoms_p = atoms.astype(pdt)
            dr_en_p = r_p[:, None, :] - atoms_p[None, :, :]
            en_base_p = _periodic_metric_base(dr_en_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p)
        else:
            en_base_p = en_base_pre
        en_005_p = _eval_metric_for_eps(en_base_p[4], en_base_p[5], en_base_p[6], _const(0.05, pdt))
    else:
        en_base_p = None
        en_005_p = None

    same_dt = (tdt == pdt)
    s1_p = r_p @ L_inv_T_p
    s1_red_p = s1_p - lax.stop_gradient(jnp.round(s1_p))
    s1_t = s1_red_p if same_dt else s1_red_p.astype(tdt)
    lat_t = lat_p if same_dt else _cast_nested(lat_p, tdt)
    ee_base_t = ee_base_p if same_dt else _cast_nested(ee_base_p, tdt)
    en_base_t = en_base_p if same_dt else _cast_nested(en_base_p, tdt)
    en_005_t = en_005_p if same_dt else _cast_nested(en_005_p, tdt)

    vh1, grad_h1, lap_h1 = _forward_laplacian_trunk(
        params, r, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt,
        lat=lat_t, ee_base=ee_base_t, en_base=en_base_t, en_005=en_005_t,
        s1_pre=s1_t,
    )
    if per_orb:
        v_env_u, g_env_u, l_env_u = _per_orbital_env_derivs(
            en_005_p, params["env_pi_up"], params["env_sigma_up"], 0, n_up, pdt, scan_dets=scan_dets
        )
        v_env_d, g_env_d, l_env_d = _per_orbital_env_derivs(
            en_005_p, params["env_pi_dn"], params["env_sigma_dn"], n_up, n_dn, pdt, scan_dets=scan_dets
        )
    elif has_atoms:
        v_env, g_env, l_env = _env_derivs(
            r, atoms, L, params["env_scale"], charges=charges, phys_dtype=pdt, en_005=en_005_p
        )
        v_env_u = v_env_d = v_env
        g_env_u = g_env_d = g_env
        l_env_u = l_env_d = l_env
    else:
        v_env_u = v_env_d = g_env_u = g_env_d = l_env_u = l_env_d = None

    la_u, sg_u, g_u, l_u = _spin_bloch_derivs(
        r, vh1, grad_h1, lap_h1, params["orb_up_re"], params["orb_up_im"],
        params["bf_shift"], kvecs_up, v_env_u, g_env_u, l_env_u,
        0, n_up, has_atoms, phys_dtype=pdt, coord_block_size=coord_block_size,
        scan_dets=scan_dets, bloch_strategy=bloch_strategy, per_orbital_env=per_orb,
    )
    la_d, sg_d, g_d, l_d = _spin_bloch_derivs(
        r, vh1, grad_h1, lap_h1, params["orb_dn_re"], params["orb_dn_im"],
        params["bf_shift"], kvecs_dn, v_env_d, g_env_d, l_env_d,
        n_up, n_dn, has_atoms, phys_dtype=pdt, coord_block_size=coord_block_size,
        scan_dets=scan_dets, bloch_strategy=bloch_strategy, per_orbital_env=per_orb,
    )

    logabs = la_u + la_d
    sign = sg_u * sg_d
    g_logdet = g_u + g_d
    lap_logdet = l_u + l_d
    det_w = (params["det_w_re"].astype(pdt) + 1j * params["det_w_im"].astype(pdt)).astype(cdt)
    valid_det = jnp.isfinite(logabs)
    max_re = jnp.max(jnp.where(valid_det, logabs, _const(-1e30, pdt)))
    safe_shift = jnp.where(valid_det, logabs - max_re, _const(-1e30, pdt))
    w_exp = jnp.where(valid_det, det_w * sign * jnp.exp(safe_shift), jnp.zeros((), dtype=cdt))
    p_k = w_exp / jnp.sum(w_exp)

    grad_slater = jnp.einsum("k,kd->d", p_k, g_logdet)
    lap_slater = jnp.sum(p_k * (lap_logdet + jnp.sum(g_logdet ** 2, axis=1)))
    beta_en = params["beta_en"] if has_atoms else _const(0.8, pdt)
    _, grad_j_3d, lap_j = _analytical_kato_jastrow(
        r, n_up, atoms, L, params["alpha_para"], params["alpha_anti"], beta_en,
        charges=charges, phys_dtype=pdt, ee_base=ee_base_p, en_base=en_base_p
    )
    grad_j = grad_j_3d.reshape(3 * n_e)
    return _const(-0.5, pdt) * (lap_slater + _const(2.0, pdt) * jnp.sum(grad_slater * grad_j)
                                + lap_j + jnp.sum(grad_j ** 2))
