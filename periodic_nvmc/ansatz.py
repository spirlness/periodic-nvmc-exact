"""C^inf smooth periodic geometry, Kato cusp Jastrows, HEG/crystal features, and ansatz."""

import math

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .config import (
    ENVELOPE_TYPES,
    REAL,
    _cast_trunk_params,
    _const,
    _eps_for_dtype,
    _has_z_feature,
    _infer_n_layers,
    _is_heg_trans_inv,
    _is_per_orbital_env,
    _is_spin_split,
    cplx_of,
)
from .ewald import _lattice_tensors, _normalize_charges

_ENV_SCAN_ELEM_THRESHOLD = 262144


def _periodic_metric_base(dr, L_inv, L_inv_T, M, MG, G_diag):
    """Shared eps-independent periodic metric quantities."""
    dt = dr.dtype
    s = dr @ L_inv_T
    theta = _const(2.0 * math.pi, dt) * s
    S = jnp.sin(theta)
    C = jnp.cos(theta)
    W = _const(1.0, dt) - C

    MS = S @ M
    MW = W @ M
    inv_4pi2 = _const(1.0 / (4.0 * math.pi * math.pi), dt)
    inv_2pi = _const(1.0 / (2.0 * math.pi), dt)
    d_sq = inv_4pi2 * (jnp.sum(S * MS, axis=-1) + jnp.sum(W * MW, axis=-1))
    q_cart = (inv_2pi * (MS * C + MW * S)) @ L_inv
    half_lap_dsq = jnp.sum(
        (C @ MG) * C + (S @ MG) * S + G_diag * (MW * C - MS * S), axis=-1
    )
    return s, S, C, W, d_sq, q_cart, half_lap_dsq


def _periodic_metric_base_ee_sym(r, L_inv, L_inv_T, M, MG, G_diag):
    """Exploit (i, j) symmetry to compute periodic metric base on upper triangle only."""
    n_e = r.shape[0]
    dt = r.dtype
    i_idx, j_idx = jnp.triu_indices(n_e, 1)
    dr_u = r[i_idx] - r[j_idx]
    s_u, S_u, C_u, W_u, dsq_u, q_u, hlap_u = _periodic_metric_base(
        dr_u, L_inv, L_inv_T, M, MG, G_diag
    )
    z3 = jnp.zeros((n_e, n_e, 3), dtype=dt)
    S = z3.at[i_idx, j_idx].set(S_u).at[j_idx, i_idx].set(-S_u)
    C = jnp.ones((n_e, n_e, 3), dtype=dt).at[i_idx, j_idx].set(C_u).at[j_idx, i_idx].set(C_u)
    W = z3.at[i_idx, j_idx].set(W_u).at[j_idx, i_idx].set(W_u)
    return s_u, S, C, W, None, None, None, (dsq_u, q_u, hlap_u)


def _eval_metric_for_eps(d_sq, q_cart, half_lap_dsq, eps_reg):
    d = jnp.sqrt(d_sq + eps_reg)
    inv_d = _const(1.0, d.dtype) / d
    g_d = q_cart * inv_d[..., None]
    g_d_sq = jnp.sum(g_d * g_d, axis=-1)
    lap_d = (half_lap_dsq - g_d_sq) * inv_d
    return d, g_d, g_d_sq, lap_d


def _periodic_metric_dist_and_derivs(dr, L, eps_reg):
    """Exact value, Cartesian gradient, and Cartesian Laplacian of the strictly periodic
    C^inf non-orthogonal metric distance:
        d_sq(s) = (1 / 4 pi^2) * [ S^T M S + W^T M W ],  d = sqrt(d_sq + eps)
    where theta = 2*pi*s, S = sin(theta), C = cos(theta), W = 1 - C, M = L^T L.

    Properties:
    - Strictly invariant under any integer lattice shift s -> s + n (n in Z^3) for
      arbitrary non-orthogonal 3x3 lattices (exact generalized Bloch periodicity).
    - Reduces identically to sum_a L_a^2 sin^2(pi s_a) / pi^2 when L is diagonal.
    - Exact isotropic Euclidean limit d(r) = ||r|| + O(||r||^3) as r -> 0 (exact Kato cusp).
    - Strictly positive on T^3 \\ {0}.
    """
    dt = dr.dtype
    _, L_inv, L_inv_T, M, G = _lattice_tensors(L, dt)
    s, _, _, _, d_sq, q_cart, half_lap_dsq = _periodic_metric_base(
        dr, L_inv, L_inv_T, M, M * G, jnp.diag(G)
    )
    d, g_d, g_d_sq, lap_d = _eval_metric_for_eps(d_sq, q_cart, half_lap_dsq, eps_reg)
    return s, d_sq, d, g_d, g_d_sq, lap_d


def _periodic_sin_cos_dist_from_lat(dr, L_inv_T, M):
    """Value-only periodic sin, 1-cos, and smooth metric d_sq reusing lattice tensors."""
    dt = dr.dtype
    s = dr @ L_inv_T
    s = s - lax.stop_gradient(jnp.round(s))
    ang = _const(2.0 * math.pi, dt) * s
    sin_a = jnp.sin(ang)
    omc_a = _const(1.0, dt) - jnp.cos(ang)
    inv_4pi2 = _const(1.0 / (4.0 * math.pi * math.pi), dt)
    d_sq = inv_4pi2 * (
        jnp.sum(sin_a * (sin_a @ M), axis=-1)
        + jnp.sum(omc_a * (omc_a @ M), axis=-1)
    )
    return sin_a, omc_a, d_sq


def _periodic_sin_cos_dist_ee_sym(r, L_inv_T, M):
    """Exploit (i, j) symmetry to compute periodic e-e sin/1-cos/d_sq on upper triangle only."""
    n_e = r.shape[0]
    dt = r.dtype
    i_idx, j_idx = jnp.triu_indices(n_e, 1)
    dr_u = r[i_idx] - r[j_idx]
    sin_u, omc_u, dsq_u = _periodic_sin_cos_dist_from_lat(dr_u, L_inv_T, M)
    z3 = jnp.zeros((n_e, n_e, 3), dtype=dt)
    sin_ee = z3.at[i_idx, j_idx].set(sin_u).at[j_idx, i_idx].set(-sin_u)
    omc_ee = z3.at[i_idx, j_idx].set(omc_u).at[j_idx, i_idx].set(omc_u)
    dsq_ee = jnp.zeros((n_e, n_e), dtype=dt).at[i_idx, j_idx].set(dsq_u).at[j_idx, i_idx].set(dsq_u)
    return sin_ee, omc_ee, dsq_ee, dsq_u


def ref_periodic_sin_cos_dist(dr, L):
    dt = dr.dtype
    _, _, L_inv_T, M, _ = _lattice_tensors(L, dt)
    return _periodic_sin_cos_dist_from_lat(dr, L_inv_T, M)


def ref_smooth_kato_jastrow_ee(r, n_up, L, alpha_para, alpha_anti, eps_reg=1e-12,
                               phys_dtype=None, dsq_ee_u_pre=None):
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    r = r.astype(dt)
    alpha_para = jnp.asarray(alpha_para, dt)
    alpha_anti = jnp.asarray(alpha_anti, dt)
    eps = _eps_for_dtype(eps_reg, dt)

    n_e = r.shape[0]
    if dsq_ee_u_pre is not None:
        i_idx, j_idx = jnp.triu_indices(n_e, 1)
        d_u = jnp.sqrt(dsq_ee_u_pre.astype(dt) + eps)
        spins = jnp.arange(n_e) < n_up
        same_u = spins[i_idx] == spins[j_idx]
        c_u = jnp.where(same_u, _const(0.25, dt), _const(0.50, dt))
        a_u = jnp.where(same_u, jnp.abs(alpha_para) + _const(1e-3, dt), jnp.abs(alpha_anti) + _const(1e-3, dt))
        return jnp.sum(-c_u * (a_u ** 2) / (a_u + d_u))

    dr = r[:, None, :] - r[None, :, :]
    _, _, d_sq = ref_periodic_sin_cos_dist(dr, L)
    eye = jnp.eye(n_e, dtype=bool)
    d = jnp.sqrt(jnp.where(eye, jnp.ones((), dt), d_sq + eps))
    spins = jnp.arange(n_e) < n_up
    same_spin = spins[:, None] == spins[None, :]
    c_mat = jnp.where(same_spin, _const(0.25, dt), _const(0.50, dt))
    a_mat = jnp.where(same_spin, jnp.abs(alpha_para) + _const(1e-3, dt), jnp.abs(alpha_anti) + _const(1e-3, dt))
    u_mat = -c_mat * (a_mat ** 2) / (a_mat + d)
    return _const(0.5, dt) * jnp.sum(jnp.where(~eye, u_mat, jnp.zeros((), dt)))


def ref_smooth_kato_jastrow_en(r, atoms, L, charges=None, Z=1.0, beta=0.8,
                               eps_reg=1e-12, phys_dtype=None, dsq_en_pre=None):
    """Independent float64 periodic electron-nuclear Kato cusp Jastrow.

    For each nucleus I with charge Z_I, uses b_I = (|beta| + 1e-3) / Z_I so
    v_I(d) = Z_I * b_I^2 / (b_I + d) satisfies exact lim_{d->0} dv_I/dd = -Z_I
    with Bohr-radius-matched screening length. Reduces identically to legacy
    Z=1.0 H-chain when charges is None or all ones.
    """
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    r = r.astype(dt)
    atoms = atoms.astype(dt)
    beta = jnp.asarray(beta, dt)
    eps = _eps_for_dtype(eps_reg, dt)

    if charges is None:
        z_arr = jnp.full((atoms.shape[0],), Z, dtype=dt)
    else:
        z_arr = jnp.asarray(charges, dtype=dt)

    if dsq_en_pre is None:
        dr = r[:, None, :] - atoms[None, :, :]
        _, _, d_sq = ref_periodic_sin_cos_dist(dr, L)
    else:
        d_sq = dsq_en_pre.astype(dt)
    d = jnp.sqrt(d_sq + eps)
    b_base = jnp.abs(beta) + _const(1e-3, dt)
    b_i = b_base / jnp.maximum(z_arr, _const(1e-6, dt))  # (n_a,)
    return jnp.sum(z_arr[None, :] * (b_i[None, :] ** 2) / (b_i[None, :] + d))


def _init_per_orbital_env_sector(key_sec, n_det, n_sig, n_atoms, z_np, dtype):
    if n_sig == 0:
        empty = jnp.zeros((n_det, 0, n_atoms), dtype=dtype)
        return empty, empty
    k_pi, k_sig = jax.random.split(key_sec)
    sig_hi = 0.8 * z_np
    sig_lo = np.minimum(0.6, 0.8 * z_np)
    frac = np.linspace(0.0, 1.0, n_sig, dtype=np.float64) if n_sig > 1 else np.array([0.5], dtype=np.float64)
    base_sig = sig_hi[None, :] * (1.0 - frac[:, None]) + sig_lo[None, :] * frac[:, None]
    noise_sig = jax.random.normal(k_sig, (n_det, n_sig, n_atoms), dtype=jnp.float64) * 0.05
    target = jnp.maximum(jnp.asarray(base_sig, dtype=jnp.float64)[None, :, :] + noise_sig, 0.15)
    u = target - 0.05
    raw_sig = (u + jnp.log(-jnp.expm1(-u))).astype(dtype)
    env_pi = (_const(1.0, dtype) + _const(0.1, dtype) * jax.random.normal(k_pi, (n_det, n_sig, n_atoms), dtype=dtype))
    return env_pi, raw_sig


def _eval_per_orbital_env(dsq_en_s, env_pi, env_sigma, dt):
    """Evaluate per-orbital periodic atomic envelope E[k, i, j] = sum_a pi_{kja} exp(-sigma_{kja} d_{ia})."""
    n_det, n_sig, n_a = env_pi.shape
    if n_sig == 0:
        return jnp.zeros((n_det, 0, 0), dtype=dt)
    d_sm = jnp.sqrt(dsq_en_s.astype(dt) + _const(0.05, dt))  # (n_sig, n_a)
    pi = env_pi.astype(dt)
    sigma = jax.nn.softplus(env_sigma.astype(dt)) + _const(0.05, dt)

    if n_det * n_sig * n_sig * n_a > _ENV_SCAN_ELEM_THRESHOLD:
        def _det_body(_, xs):
            pi_k, sig_k = xs
            phi_k = pi_k[None, :, :] * jnp.exp(-sig_k[None, :, :] * d_sm[:, None, :])
            return None, jnp.sum(phi_k, axis=-1)

        _, env_all = lax.scan(_det_body, None, (pi, sigma))
        return env_all

    return jnp.einsum(
        "kja,kija->kij", pi, jnp.exp(-sigma[:, None, :, :] * d_sm[None, :, None, :])
    )


def init_ref_params(key, n_e, n_up, d1=24, d2=12, n_det=4, has_atoms=False,
                    dtype=REAL, n_layers=2, spin_split=False, has_z_feature=False,
                    heg_trans_inv=True, envelope_type="shared", n_atoms=None,
                    atom_charges=None):
    """Initialize periodic equivariant NN-VMC parameters for arbitrary depth, width, and spin.

    When ``has_atoms=False`` and ``heg_trans_inv=True`` (default), uses 2-channel strictly
    continuous-translation-invariant spin 1e features instead of cell-anchored trigonometric
    coordinates. When ``has_atoms=True`` and ``envelope_type="per_orbital"``, initializes
    learnable per-orbital periodic atomic envelopes (``env_pi_*``, ``env_sigma_*``) instead
    of a single shared scalar ``env_scale``.
    """
    if envelope_type not in ENVELOPE_TYPES:
        raise ValueError(f"envelope_type must be one of {ENVELOPE_TYPES}, got {envelope_type!r}")
    key = jnp.asarray(key)
    n_layers = int(n_layers)
    n_e = int(n_e)
    n_up = int(n_up)
    n_dn = n_e - n_up
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    if not (0 <= n_up <= n_e):
        raise ValueError(f"n_up={n_up} must satisfy 0 <= n_up <= n_e={n_e}")
    use_per_orb = bool(has_atoms and envelope_type == "per_orbital")
    if use_per_orb:
        if n_atoms is None or int(n_atoms) < 1:
            raise ValueError(f"n_atoms >= 1 is required when envelope_type='per_orbital', got {n_atoms!r}")
        n_a = int(n_atoms)
        if atom_charges is None:
            z_np = np.ones((n_a,), dtype=np.float64)
        else:
            z_np = np.asarray(atom_charges, dtype=np.float64).reshape(-1)
            if z_np.shape != (n_a,):
                raise ValueError(f"atom_charges shape {z_np.shape} != ({n_a},)")
    else:
        n_a = 0
        z_np = None

    if has_atoms:
        in_1e = 6 + (8 if has_z_feature else 7)
    else:
        in_1e = 2 if heg_trans_inv else 6
    in_2e = 8
    cat_dim = (3 * d1 + 2 * d2) if spin_split else (2 * d1 + d2)

    def sc(fi):
        return 1.0 / math.sqrt(fi)

    def rnd(k, shp, s):
        return jax.random.normal(k, shp, dtype=dtype) * _const(s, dtype)

    # Preserve exact RNG split sequence for n_layers == 2 legacy regression
    if n_layers == 2:
        keys = jax.random.split(key, 10)
        k_in1, k_in2 = keys[0], keys[1]
        k_l1_1, k_l1_2, k_l2_1 = keys[2], keys[3], keys[4]
        k_orb = keys[5:10]
        layer_keys_1 = [k_l1_1, k_l2_1]
        layer_keys_2 = [k_l1_2]
    else:
        n_keys = 2 + n_layers + (n_layers - 1) + 5
        keys = jax.random.split(key, n_keys)
        k_in1, k_in2 = keys[0], keys[1]
        ptr = 2
        layer_keys_1 = list(keys[ptr:ptr + n_layers])
        ptr += n_layers
        layer_keys_2 = list(keys[ptr:ptr + (n_layers - 1)])
        ptr += (n_layers - 1)
        k_orb = keys[ptr:ptr + 5]

    params = {
        "w1_in": rnd(k_in1, (in_1e, d1), sc(in_1e)),
        "b1_in": jnp.zeros((d1,), dtype=dtype),
        "w2_in": rnd(k_in2, (in_2e, d2), sc(in_2e)),
        "b2_in": jnp.zeros((d2,), dtype=dtype),
    }
    for idx in range(n_layers):
        lnum = idx + 1
        params[f"w1_l{lnum}"] = rnd(layer_keys_1[idx], (cat_dim, d1), sc(cat_dim))
        params[f"b1_l{lnum}"] = jnp.zeros((d1,), dtype=dtype)
        if idx < n_layers - 1:
            params[f"w2_l{lnum}"] = rnd(layer_keys_2[idx], (d2, d2), sc(d2))
            params[f"b2_l{lnum}"] = jnp.zeros((d2,), dtype=dtype)

    params.update({
        "orb_up_re": rnd(k_orb[0], (n_det, n_up, d1), 0.15 * sc(d1)),
        "orb_up_im": rnd(k_orb[1], (n_det, n_up, d1), 0.15 * sc(d1)),
        "orb_dn_re": rnd(k_orb[2], (n_det, n_dn, d1), 0.15 * sc(d1)),
        "orb_dn_im": rnd(k_orb[3], (n_det, n_dn, d1), 0.15 * sc(d1)),
        "bf_shift": rnd(k_orb[4], (d1, 3), 0.05 * sc(d1)),
        "det_w_re": jnp.ones((n_det,), dtype=dtype) / n_det,
        "det_w_im": jnp.zeros((n_det,), dtype=dtype),
        "alpha_para": _const(0.6, dtype),
        "alpha_anti": _const(0.6, dtype),
        "beta_en": _const(0.8, dtype),
    })
    if use_per_orb:
        k_env_u, k_env_d = jax.random.split(jax.random.fold_in(key, 99173))
        env_pi_up, env_sigma_up = _init_per_orbital_env_sector(k_env_u, n_det, n_up, n_a, z_np, dtype)
        env_pi_dn, env_sigma_dn = _init_per_orbital_env_sector(k_env_d, n_det, n_dn, n_a, z_np, dtype)
        params["env_pi_up"] = env_pi_up
        params["env_sigma_up"] = env_sigma_up
        params["env_pi_dn"] = env_pi_dn
        params["env_sigma_dn"] = env_sigma_dn
    else:
        params["env_scale"] = _const(0.25, dtype)
    return params


def _compute_f1_f2(r_t, L_t, n_up, atoms_t=None, charges_t=None, include_z=False,
                   ee_geom_pre=None, en_geom_pre=None, s1_pre=None, heg_trans_inv=False):
    dt = r_t.dtype
    n_e = r_t.shape[0]
    need_lat = (
        ee_geom_pre is None
        or (atoms_t is not None and (s1_pre is None or en_geom_pre is None))
        or (atoms_t is None and (not heg_trans_inv) and s1_pre is None)
    )
    if need_lat:
        _, _, L_inv_T, M, _ = _lattice_tensors(L_t, dt)
    else:
        L_inv_T = M = None

    if atoms_t is None and heg_trans_inv:
        spins = jnp.arange(n_e) < n_up
        f1 = jnp.stack([spins.astype(dt), (~spins).astype(dt)], axis=-1)
    else:
        if s1_pre is None:
            s1 = r_t @ L_inv_T
            s1 = s1 - lax.stop_gradient(jnp.round(s1))
        else:
            s1 = s1_pre
        ang1 = _const(2.0 * math.pi, dt) * s1
        f1 = jnp.concatenate([jnp.sin(ang1), _const(1.0, dt) - jnp.cos(ang1)], axis=-1)
        if atoms_t is not None:
            if en_geom_pre is None:
                sin_en, omc_en, dsq_en = _periodic_sin_cos_dist_from_lat(
                    r_t[:, None, :] - atoms_t[None, :, :], L_inv_T, M
                )
            else:
                sin_en, omc_en, dsq_en = en_geom_pre
            d_sm = jnp.sqrt(dsq_en + _const(0.05, dt))
            w_en = jnp.exp(-d_sm)
            w_en = w_en / (jnp.sum(w_en, axis=-1, keepdims=True) + _const(1e-8, dt))
            parts = [
                jnp.einsum("ia,iad->id", w_en, sin_en),
                jnp.einsum("ia,iad->id", w_en, omc_en),
                jnp.sum(w_en * d_sm, axis=-1, keepdims=True),
            ]
            if include_z:
                z_arr = jnp.ones((atoms_t.shape[0],), dtype=dt) if charges_t is None else charges_t.astype(dt)
                z_norm = z_arr / jnp.maximum(jnp.max(z_arr), _const(1.0, dt))
                parts.append(jnp.sum(w_en * z_norm[None, :], axis=-1, keepdims=True))
            f1 = jnp.concatenate([f1] + parts, axis=-1)

    if ee_geom_pre is None:
        sin_ee, omc_ee, dsq_ee, _ = _periodic_sin_cos_dist_ee_sym(r_t, L_inv_T, M)
    else:
        sin_ee, omc_ee, dsq_ee = ee_geom_pre
    d_sm_ee = jnp.sqrt(dsq_ee + _const(0.04, dt))
    spins = jnp.arange(n_e) < n_up
    same_sp = (spins[:, None] == spins[None, :]).astype(dt)[..., None]
    f2 = jnp.concatenate([sin_ee, omc_ee, d_sm_ee[..., None], same_sp], axis=-1)
    return f1, f2


def _pool_cat_1e(h1, h2, n_up, spin_split):
    if not spin_split:
        h1_mean = jnp.broadcast_to(jnp.mean(h1, axis=0, keepdims=True), h1.shape)
        return jnp.concatenate([h1, h1_mean, jnp.mean(h2, axis=1)], axis=-1)
    n_e, d1 = h1.shape
    n_dn = n_e - n_up
    d2 = h2.shape[-1]
    dt = h1.dtype
    if n_up > 0:
        h1_up_m = jnp.broadcast_to(jnp.mean(h1[:n_up], axis=0, keepdims=True), (n_e, d1))
        h2_up_m = jnp.mean(h2[:, :n_up], axis=1)
    else:
        h1_up_m = jnp.zeros((n_e, d1), dtype=dt)
        h2_up_m = jnp.zeros((n_e, d2), dtype=dt)
    if n_dn > 0:
        h1_dn_m = jnp.broadcast_to(jnp.mean(h1[n_up:], axis=0, keepdims=True), (n_e, d1))
        h2_dn_m = jnp.mean(h2[:, n_up:], axis=1)
    else:
        h1_dn_m = jnp.zeros((n_e, d1), dtype=dt)
        h2_dn_m = jnp.zeros((n_e, d2), dtype=dt)
    return jnp.concatenate([h1, h1_up_m, h1_dn_m, h2_up_m, h2_dn_m], axis=-1)


def ref_compute_h1(params, r, L, n_up, atoms=None, charges=None, trunk_dtype=None,
                   z_hooks=None, return_acts=False,
                   ee_geom_pre=None, en_geom_pre=None, s1_pre=None):
    """Scalar trunk forward pass supporting arbitrary depth, spin-split pooling, and KFAC hooks."""
    dt = r.dtype if trunk_dtype is None else jnp.dtype(trunk_dtype)
    r_t = r.astype(dt)
    L_t = jnp.asarray(L, dtype=dt)
    atoms_t = None if atoms is None else atoms.astype(dt)
    charges_t = None if charges is None else jnp.asarray(charges, dtype=dt)
    pt = _cast_trunk_params(params, dt)
    n_layers = _infer_n_layers(params)
    spin_split = _is_spin_split(params)
    include_z = _has_z_feature(params, atoms is not None)
    heg_ti = _is_heg_trans_inv(params, atoms is not None)

    f1, f2 = _compute_f1_f2(
        r_t, L_t, n_up, atoms_t=atoms_t, charges_t=charges_t, include_z=include_z,
        ee_geom_pre=ee_geom_pre, en_geom_pre=en_geom_pre, s1_pre=s1_pre,
        heg_trans_inv=heg_ti,
    )
    acts = {} if return_acts else None

    def _add_hook(name, y):
        if z_hooks is not None and name in z_hooks:
            return y + z_hooks[name].astype(dt)
        return y

    if return_acts:
        acts["w1_in"] = f1
        acts["w2_in"] = f2
    h1 = jnp.tanh(_add_hook("w1_in", f1 @ pt["w1_in"] + pt["b1_in"]))
    h2 = jnp.tanh(_add_hook("w2_in", f2 @ pt["w2_in"] + pt["b2_in"]))

    for idx in range(n_layers):
        lnum = idx + 1
        k1 = f"w1_l{lnum}"
        c1 = _pool_cat_1e(h1, h2, n_up, spin_split)
        if return_acts:
            acts[k1] = c1
        h1 = h1 + jnp.tanh(_add_hook(k1, c1 @ pt[k1] + pt[f"b1_l{lnum}"]))
        if idx < n_layers - 1:
            k2 = f"w2_l{lnum}"
            if return_acts:
                acts[k2] = h2
            h2 = h2 + jnp.tanh(_add_hook(k2, h2 @ pt[k2] + pt[f"b2_l{lnum}"]))

    if return_acts:
        return h1, acts
    return h1


def ref_build_bloch_matrices(params, r, h1, kvecs_up, kvecs_dn, L, n_up,
                             atoms=None, charges=None, phys_dtype=None, z_hooks=None,
                             dsq_en_pre=None):
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    cdt = cplx_of(dt)
    r_p = r.astype(dt)
    h1_p = h1.astype(dt)
    L_p = jnp.asarray(L, dtype=dt)
    kv_u = kvecs_up.astype(dt)
    kv_d = kvecs_dn.astype(dt)
    bf_shift = params["bf_shift"].astype(dt)

    r_eff = r_p + h1_p @ bf_shift
    phase_up = jnp.exp(1j * (r_eff[:n_up] @ kv_u.T)).astype(cdt)
    phase_dn = jnp.exp(1j * (r_eff[n_up:] @ kv_d.T)).astype(cdt)

    m_up_re = _const(1.0, dt) + jnp.einsum("id,kjd->kij", h1_p[:n_up], params["orb_up_re"].astype(dt))
    m_up_im = jnp.einsum("id,kjd->kij", h1_p[:n_up], params["orb_up_im"].astype(dt))
    m_dn_re = _const(1.0, dt) + jnp.einsum("id,kjd->kij", h1_p[n_up:], params["orb_dn_re"].astype(dt))
    m_dn_im = jnp.einsum("id,kjd->kij", h1_p[n_up:], params["orb_dn_im"].astype(dt))

    if z_hooks is not None:
        if "orb_up_re" in z_hooks:
            m_up_re = m_up_re + z_hooks["orb_up_re"].astype(dt)
        if "orb_up_im" in z_hooks:
            m_up_im = m_up_im + z_hooks["orb_up_im"].astype(dt)
        if "orb_dn_re" in z_hooks:
            m_dn_re = m_dn_re + z_hooks["orb_dn_re"].astype(dt)
        if "orb_dn_im" in z_hooks:
            m_dn_im = m_dn_im + z_hooks["orb_dn_im"].astype(dt)

    A_up = (m_up_re + 1j * m_up_im).astype(cdt) * phase_up[None, :, :]
    A_dn = (m_dn_re + 1j * m_dn_im).astype(cdt) * phase_dn[None, :, :]
    if atoms is not None:
        atoms_p = atoms.astype(dt)
        if dsq_en_pre is None:
            _, _, dsq_en = ref_periodic_sin_cos_dist(r_p[:, None, :] - atoms_p[None, :, :], L_p)
        else:
            dsq_en = dsq_en_pre.astype(dt)
        if _is_per_orbital_env(params):
            env_up = _eval_per_orbital_env(dsq_en[:n_up], params["env_pi_up"], params["env_sigma_up"], dt)
            env_dn = _eval_per_orbital_env(dsq_en[n_up:], params["env_pi_dn"], params["env_sigma_dn"], dt)
            A_up = A_up * env_up.astype(cdt)
            A_dn = A_dn * env_dn.astype(cdt)
        else:
            z_arr = _normalize_charges(atoms_p, charges, dt)
            alpha_a = _const(0.8, dt) * z_arr
            env = 1.0 + jnp.abs(params["env_scale"].astype(dt)) * jnp.sum(
                jnp.exp(-alpha_a[None, :] * jnp.sqrt(dsq_en + _const(0.05, dt))), axis=-1)
            A_up = A_up * env[:n_up][None, :, None]
            A_dn = A_dn * env[n_up:][None, :, None]
    return A_up, A_dn


def ref_log_psi_complex(params, r, kvecs_up, kvecs_dn, L, n_up, atoms=None,
                        trunk_dtype=None, phys_dtype=None, charges=None,
                        z_hooks=None, return_acts=False):
    pdt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    tdt = pdt if trunk_dtype is None else jnp.dtype(trunk_dtype)
    cdt = cplx_of(pdt)
    n_e = r.shape[0]
    n_dn = n_e - n_up
    n_det = params["orb_up_re"].shape[0]

    # Shared periodic geometry computed once in phys_dtype (upper-triangle e-e + single e-N)
    # and reused across trunk, atomic envelope, and Kato Jastrow (MCMC + Pass-2 VJP fusion).
    r_p = r.astype(pdt)
    L_p = jnp.asarray(L, dtype=pdt)
    _, _, L_inv_T_p, M_p, _ = _lattice_tensors(L_p, pdt)
    s1_p = r_p @ L_inv_T_p
    s1_red_p = s1_p - lax.stop_gradient(jnp.round(s1_p))
    sin_ee_p, omc_ee_p, dsq_ee_p, dsq_ee_u_p = _periodic_sin_cos_dist_ee_sym(r_p, L_inv_T_p, M_p)
    if atoms is not None:
        atoms_p = atoms.astype(pdt)
        sin_en_p, omc_en_p, dsq_en_p = _periodic_sin_cos_dist_from_lat(
            r_p[:, None, :] - atoms_p[None, :, :], L_inv_T_p, M_p
        )
    else:
        sin_en_p = omc_en_p = dsq_en_p = None

    same_dt = (tdt == pdt)
    s1_t = s1_red_p if same_dt else s1_red_p.astype(tdt)
    ee_geom_t = (sin_ee_p, omc_ee_p, dsq_ee_p) if same_dt else (
        sin_ee_p.astype(tdt), omc_ee_p.astype(tdt), dsq_ee_p.astype(tdt)
    )
    en_geom_t = None if atoms is None else (
        (sin_en_p, omc_en_p, dsq_en_p) if same_dt else (
            sin_en_p.astype(tdt), omc_en_p.astype(tdt), dsq_en_p.astype(tdt)
        )
    )

    if return_acts:
        h1, acts = ref_compute_h1(
            params, r, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, z_hooks=z_hooks, return_acts=True,
            ee_geom_pre=ee_geom_t, en_geom_pre=en_geom_t, s1_pre=s1_t,
        )
        if n_up > 0:
            acts["orb_up_re"] = h1[:n_up].astype(pdt)
            acts["orb_up_im"] = h1[:n_up].astype(pdt)
        if n_dn > 0:
            acts["orb_dn_re"] = h1[n_up:].astype(pdt)
            acts["orb_dn_im"] = h1[n_up:].astype(pdt)
    else:
        h1 = ref_compute_h1(
            params, r, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, z_hooks=z_hooks, return_acts=False,
            ee_geom_pre=ee_geom_t, en_geom_pre=en_geom_t, s1_pre=s1_t,
        )
        acts = None

    A_up, A_dn = ref_build_bloch_matrices(
        params, r, h1, kvecs_up, kvecs_dn, L, n_up,
        atoms=atoms, charges=charges, phys_dtype=pdt, z_hooks=z_hooks,
        dsq_en_pre=dsq_en_p,
    )
    if n_up > 0:
        su, lu = jnp.linalg.slogdet(A_up)
    else:
        su = jnp.ones((n_det,), dtype=cdt)
        lu = jnp.zeros((n_det,), dtype=pdt)
    if n_dn > 0:
        sd, ld = jnp.linalg.slogdet(A_dn)
    else:
        sd = jnp.ones((n_det,), dtype=cdt)
        ld = jnp.zeros((n_det,), dtype=pdt)
    logabs = lu + ld
    sign = su * sd
    dw = (params["det_w_re"].astype(pdt) + 1j * params["det_w_im"].astype(pdt)).astype(cdt)
    valid_det = jnp.isfinite(logabs)
    mre = jnp.max(jnp.where(valid_det, logabs, _const(-1e30, pdt)))
    safe_shift = jnp.where(valid_det, logabs - mre, _const(-1e30, pdt))
    scaled_det = jnp.where(valid_det, sign * jnp.exp(safe_shift), jnp.zeros((), dtype=cdt))
    log_slater = mre + jnp.log(jnp.sum(dw * scaled_det))
    jast = ref_smooth_kato_jastrow_ee(
        r, n_up, L, params["alpha_para"], params["alpha_anti"],
        phys_dtype=pdt, dsq_ee_u_pre=dsq_ee_u_p,
    )
    if atoms is not None:
        jast = jast + ref_smooth_kato_jastrow_en(
            r, atoms, L, charges=charges, beta=params["beta_en"],
            phys_dtype=pdt, dsq_en_pre=dsq_en_p,
        )
    out = (log_slater + jast).astype(cdt)
    if return_acts:
        return out, acts
    return out
