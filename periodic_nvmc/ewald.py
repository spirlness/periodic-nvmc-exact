"""General 3x3 lattice geometry and O(N_e N_G) heteronuclear 3D Ewald summation."""

import math

import numpy as np
from scipy.special import erfc as sp_erfc

import jax.numpy as jnp
from jax import lax

from .config import REAL, _const, _eps_for_dtype


def as_lattice_matrix_np(lattice):
    """Normalize (3,) diagonal or (3, 3) column-vector Bravais lattice to float64 (3, 3)."""
    arr = np.asarray(lattice, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (3,):
            raise ValueError(f"1D lattice must have shape (3,), got {arr.shape}")
        return np.diag(arr)
    if arr.shape != (3, 3):
        raise ValueError(f"2D lattice must have shape (3, 3), got {arr.shape}")
    if abs(np.linalg.det(arr)) < 1e-12:
        raise ValueError("Singular lattice matrix (det ~ 0)")
    return arr


def _lattice_tensors(L, dt):
    """Return (L_mat, L_inv, L_inv_T, M, G) all in dtype dt.

    Convention: columns of L_mat are primitive/supercell vectors [a_1, a_2, a_3],
    so Cartesian row vectors satisfy r = s @ L_mat.T and s = r @ L_inv.T.
    """
    L_arr = jnp.asarray(L, dtype=dt)
    if L_arr.ndim == 1:
        L_mat = jnp.diag(L_arr)
        L_inv = jnp.diag(1.0 / L_arr)
    else:
        L_mat = L_arr
        L_inv = jnp.linalg.inv(L_mat)
    L_inv_T = L_inv.T
    M = L_mat.T @ L_mat
    G = L_inv @ L_inv_T
    return L_mat, L_inv, L_inv_T, M, G


def wrap_positions(r, L):
    """Wrap Cartesian coordinates (..., 3) into the primitive cell [0, 1)^3 in fractional space."""
    dt = r.dtype
    L_mat, _, L_inv_T, _, _ = _lattice_tensors(L, dt)
    s = r @ L_inv_T
    s_w = s - jnp.floor(s)
    return s_w @ L_mat.T


def min_image_displacement(dr, L):
    """Wrap Cartesian displacement (..., 3) into [-0.5, 0.5)^3 in fractional coordinates."""
    dt = dr.dtype
    L_mat, _, L_inv_T, _, _ = _lattice_tensors(L, dt)
    ds = dr @ L_inv_T
    ds_w = ds - jnp.round(ds)
    return ds_w @ L_mat.T


def _normalize_charges(atoms, charges, dt):
    if atoms is None:
        return None
    n_a = atoms.shape[0]
    if charges is None:
        return jnp.ones((n_a,), dtype=dt)
    z = jnp.asarray(charges, dtype=dt)
    if z.shape != (n_a,):
        raise ValueError(f"charges shape {z.shape} does not match atoms shape {atoms.shape}")
    return z


def build_ewald_params(lattice, n_real=None, n_rec=None, kappa=None, dtype=REAL,
                       atoms=None, charges=None):
    """Build exact 3D Ewald summation parameters for general 3x3 lattice and charges Z_I.

    If ``lattice`` is 1D ``(3,)``, preserves bit-compatible orthorhombic grids for
    regression parity with ``benchmark_core.py``. If ``n_real`` or ``n_rec`` is
    ``None``, automatically selects converged shells (tol ~ 1e-14) accounting for
    cell skewness via perpendicular lattice heights.
    """
    L_in = np.asarray(lattice, dtype=np.float64)
    is_diag_input = (L_in.ndim == 1)
    L_mat = as_lattice_matrix_np(L_in)
    L_inv = np.linalg.inv(L_mat)
    vol = float(abs(np.linalg.det(L_mat)))
    B_mat = 2.0 * np.pi * L_inv.T  # columns are b_1, b_2, b_3

    if kappa is None:
        kappa = 2.8 / (vol ** (1.0 / 3.0))
    kappa = float(kappa)

    # Column norms of L_mat (||a_alpha||) and B_mat (||b_alpha||)
    a_norms = np.linalg.norm(L_mat, axis=0)
    b_norms = np.linalg.norm(B_mat, axis=0)

    if n_real is None:
        # Ensure erfc(kappa * R_cut) < 1e-14 (kappa * R_cut >= 5.6) plus half-cell margin
        r_cut = 5.6 / kappa + 0.5 * float(np.sum(a_norms))
        n_real_vec = np.maximum(2, np.ceil(r_cut * b_norms / (2.0 * np.pi)).astype(int))
        use_sphere_r = True
        r_sphere_cut = r_cut
    else:
        n_real_vec = np.array([int(n_real)] * 3, dtype=int)
        use_sphere_r = False
        r_sphere_cut = None

    if n_rec is None:
        # Ensure exp(-G_cut^2 / (4 kappa^2)) < 1e-14 => G_cut >= 11.4 * kappa
        g_cut = 11.4 * kappa
        n_rec_vec = np.maximum(3, np.ceil(g_cut * a_norms / (2.0 * np.pi)).astype(int))
        use_sphere_g = True
        g_sphere_cut = g_cut
    else:
        n_rec_vec = np.array([int(n_rec)] * 3, dtype=int)
        use_sphere_g = False
        g_sphere_cut = None

    ranges_r = [np.arange(-int(m), int(m) + 1) for m in n_real_vec]
    grid_r = np.stack(np.meshgrid(*ranges_r, indexing="ij"), axis=-1).reshape(-1, 3)
    R_vecs = grid_r @ L_mat.T
    if use_sphere_r:
        R_vecs = R_vecs[np.linalg.norm(R_vecs, axis=-1) <= r_sphere_cut + 1e-12]
    R_nz = R_vecs[np.linalg.norm(R_vecs, axis=-1) > 1e-12]

    ranges_g = [np.arange(-int(m), int(m) + 1) for m in n_rec_vec]
    grid_g = np.stack(np.meshgrid(*ranges_g, indexing="ij"), axis=-1).reshape(-1, 3)
    G_vecs = grid_g @ B_mat.T
    G_sq = np.sum(G_vecs ** 2, axis=-1)
    mask = G_sq > 1e-12
    if use_sphere_g:
        mask = mask & (G_sq <= g_sphere_cut ** 2 + 1e-12)
    G_vecs, G_sq = G_vecs[mask], G_sq[mask]
    G_weights = (4.0 * np.pi / vol) * np.exp(-G_sq / (4.0 * kappa ** 2)) / G_sq

    r_norms = np.linalg.norm(R_nz, axis=-1)
    madelung = float(
        np.sum(sp_erfc(kappa * r_norms) / r_norms)
        + np.sum(G_weights)
        - 2.0 * kappa / np.sqrt(np.pi)
        - np.pi / (vol * kappa ** 2)
    )

    ew = {
        # Keep 1D L when diagonal input was passed (backward compatibility for callers),
        # while always providing full 3x3 L_mat and L_inv.
        "L": jnp.array(L_in if is_diag_input else L_mat, dtype=dtype),
        "L_mat": jnp.array(L_mat, dtype=dtype),
        "L_inv": jnp.array(L_inv, dtype=dtype),
        "B_mat": jnp.array(B_mat, dtype=dtype),
        "vol": vol,
        "kappa": kappa,
        "n_real": None if n_real is None else int(n_real),
        "n_rec": None if n_rec is None else int(n_rec),
        "R_vecs": jnp.array(R_vecs, dtype=dtype),
        "G_vecs": jnp.array(G_vecs, dtype=dtype),
        "G_weights": jnp.array(G_weights, dtype=dtype),
        "madelung": madelung,
    }
    if atoms is not None:
        atoms_np = np.asarray(atoms, dtype=np.float64)
        n_a = atoms_np.shape[0]
        if charges is None:
            z_np = np.ones((n_a,), dtype=np.float64)
        else:
            z_np = np.asarray(charges, dtype=np.float64)
            if z_np.shape != (n_a,):
                raise ValueError(f"charges shape {z_np.shape} != ({n_a},)")
        if n_a >= 2:
            i_a, j_a = np.triu_indices(n_a, 1)
            dr_nn = atoms_np[i_a] - atoms_np[j_a]
            ds_nn = dr_nn @ L_inv.T
            dr_nn_w = (ds_nn - np.round(ds_nn)) @ L_mat.T
            dist_nn = np.linalg.norm(dr_nn_w[:, None, :] + R_vecs[None, :, :], axis=-1)
            safe_nn = np.where(dist_nn > 1e-12, dist_nn, 1.0)
            pair_erfc = np.sum(np.where(dist_nn > 1e-12, sp_erfc(kappa * safe_nn) / safe_nn, 0.0), axis=-1)
            v_nn_real = float(np.sum((z_np[i_a] * z_np[j_a]) * pair_erfc))
        else:
            v_nn_real = 0.0
        G_dot_a = atoms_np @ G_vecs.T
        cos_a = np.sum(z_np[:, None] * np.cos(G_dot_a), axis=0)
        sin_a = np.sum(z_np[:, None] * np.sin(G_dot_a), axis=0)
        ew["charges"] = jnp.array(z_np, dtype=dtype)
        ew["sum_z"] = float(np.sum(z_np))
        ew["sum_z2"] = float(np.sum(z_np ** 2))
        ew["v_nn_real"] = jnp.asarray(v_nn_real, dtype=dtype)
        ew["cos_a"] = jnp.array(cos_a, dtype=dtype)
        ew["sin_a"] = jnp.array(sin_a, dtype=dtype)
    return ew


def get_closed_shell_kvecs(n_orb, lattice, twist_frac=np.zeros(3), dtype=REAL):
    """Build closed-shell plane-wave k-vectors for arbitrary 3x3 Bravais lattice.

    Uses Cauchy-Schwarz index bounds |m_a + t_a| <= k_cut * ||a_a|| / (2*pi)
    so skewed cells never miss low-energy reciprocal shells. Returns an empty
    ``(0, 3)`` array when ``n_orb == 0`` (fully spin-polarized sectors).
    """
    n_orb = int(n_orb)
    if n_orb == 0:
        return jnp.zeros((0, 3), dtype=dtype)
    L_mat = as_lattice_matrix_np(lattice)
    L_inv = np.linalg.inv(L_mat)
    B_mat = 2.0 * np.pi * L_inv.T
    vol = float(abs(np.linalg.det(L_mat)))
    a_norms = np.linalg.norm(L_mat, axis=0)
    twist = np.asarray(twist_frac, dtype=np.float64)

    k_fermi = ((6.0 * math.pi ** 2 * max(n_orb, 1)) / vol) ** (1.0 / 3.0)
    k_cut = 1.8 * k_fermi
    n_max = np.maximum(3, np.ceil(k_cut * a_norms / (2.0 * np.pi) + np.abs(twist) + 1.0).astype(int))
    while int(np.prod(2 * n_max + 1)) < 2 * n_orb:
        n_max = n_max + 1

    axes = [np.arange(-int(m), int(m) + 1) for m in n_max]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    kvecs = (grid + twist[None, :]) @ B_mat.T
    order = np.argsort(0.5 * np.sum(kvecs ** 2, axis=-1), kind="mergesort")
    return jnp.array(kvecs[order[:n_orb]], dtype=dtype)


def fast_heg_potential_energy(r, ewald):
    """Exact O(N_e N_G) structure-factor Ewald potential for 3D HEG (general 3x3 lattice)."""
    n_e = r.shape[0]
    L_mat = ewald["L_mat"] if "L_mat" in ewald else jnp.diag(ewald["L"])
    dt = L_mat.dtype
    r = r.astype(dt)
    kappa = _const(ewald["kappa"], dt)
    eps = _eps_for_dtype(1e-12, dt)

    L_inv = ewald["L_inv"] if "L_inv" in ewald else jnp.linalg.inv(L_mat)
    i_idx, j_idx = jnp.triu_indices(n_e, 1)
    s_ee = (r[i_idx] - r[j_idx]) @ L_inv.T
    dr_w = (s_ee - jnp.round(s_ee)) @ L_mat.T
    diff = dr_w[:, None, :] + ewald["R_vecs"]
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
    safe = jnp.where(dist > eps, dist, jnp.ones((), dt))
    v_real = jnp.sum(jnp.where(dist > eps, lax.erfc(kappa * safe) / safe, jnp.zeros((), dt)))

    G_dot_r = r @ ewald["G_vecs"].T
    cos_G = jnp.sum(jnp.cos(G_dot_r), axis=0)
    sin_G = jnp.sum(jnp.sin(G_dot_r), axis=0)
    v_rec = _const(0.5, dt) * jnp.sum(ewald["G_weights"] * (cos_G * cos_G + sin_G * sin_G - _const(n_e, dt)))

    v_bg = _const(0.5 * n_e * (n_e - 1) * (-math.pi / (ewald["vol"] * ewald["kappa"] ** 2)), dt)
    v_self = _const(0.5 * n_e * ewald["madelung"], dt)
    return v_real + v_rec + v_bg + v_self


def fast_crystal_potential_energy(r, atoms, ewald, charges=None):
    """Exact O(N_e N_G) structure-factor Ewald potential for arbitrary periodic crystals.

    Handles general non-orthogonal 3x3 lattices, heteronuclear nuclear charges Z_I,
    and optional net background charge Q_tot = sum(Z_I) - N_e.
    """
    n_e, n_a = r.shape[0], atoms.shape[0]
    L_mat = ewald["L_mat"] if "L_mat" in ewald else jnp.diag(ewald["L"])
    dt = L_mat.dtype
    r = r.astype(dt)
    atoms = atoms.astype(dt)
    if charges is not None:
        z = jnp.asarray(charges, dtype=dt)
    elif "charges" in ewald:
        z = ewald["charges"].astype(dt)
    else:
        z = jnp.ones((n_a,), dtype=dt)
    kappa = _const(ewald["kappa"], dt)
    eps = _eps_for_dtype(1e-12, dt)

    L_inv = ewald["L_inv"] if "L_inv" in ewald else jnp.linalg.inv(L_mat)
    L_inv_T = L_inv.T
    L_mat_T = L_mat.T
    i_idx, j_idx = jnp.triu_indices(n_e, 1)
    s_ee = (r[i_idx] - r[j_idx]) @ L_inv_T
    dr_ee_w = (s_ee - jnp.round(s_ee)) @ L_mat_T
    diff_ee = dr_ee_w[:, None, :] + ewald["R_vecs"]
    dist_ee = jnp.sqrt(jnp.sum(diff_ee * diff_ee, axis=-1))
    safe_ee = jnp.where(dist_ee > eps, dist_ee, jnp.ones((), dt))
    v_ee_real = jnp.sum(jnp.where(dist_ee > eps, lax.erfc(kappa * safe_ee) / safe_ee, jnp.zeros((), dt)))

    s_en = (r[:, None, :] - atoms[None, :, :]) @ L_inv_T
    dr_en_w = (s_en - jnp.round(s_en)) @ L_mat_T
    diff_en = dr_en_w[:, :, None, :] + ewald["R_vecs"]
    dist_en = jnp.sqrt(jnp.sum(diff_en * diff_en, axis=-1))
    safe_en = jnp.where(dist_en > eps, dist_en, jnp.ones((), dt))
    en_erfc = jnp.sum(jnp.where(dist_en > eps, lax.erfc(kappa * safe_en) / safe_en, jnp.zeros((), dt)), axis=-1)
    v_en_real = -jnp.sum(en_erfc * z[None, :])

    if "v_nn_real" in ewald and charges is None:
        v_nn_real = ewald["v_nn_real"]
    else:
        if n_a >= 2:
            i_a, j_a = jnp.triu_indices(n_a, 1)
            s_nn = (atoms[i_a] - atoms[j_a]) @ L_inv_T
            dr_nn_w = (s_nn - jnp.round(s_nn)) @ L_mat_T
            diff_nn = dr_nn_w[:, None, :] + ewald["R_vecs"]
            dist_nn = jnp.sqrt(jnp.sum(diff_nn * diff_nn, axis=-1))
            safe_nn = jnp.where(dist_nn > eps, dist_nn, jnp.ones((), dt))
            nn_erfc = jnp.sum(jnp.where(dist_nn > eps, lax.erfc(kappa * safe_nn) / safe_nn, jnp.zeros((), dt)), axis=-1)
            v_nn_real = jnp.sum((z[i_a] * z[j_a]) * nn_erfc)
        else:
            v_nn_real = jnp.zeros((), dtype=dt)

    G_dot_r = r @ ewald["G_vecs"].T
    cos_e = jnp.sum(jnp.cos(G_dot_r), axis=0)
    sin_e = jnp.sum(jnp.sin(G_dot_r), axis=0)
    if "cos_a" in ewald and "sin_a" in ewald and charges is None:
        cos_a, sin_a = ewald["cos_a"], ewald["sin_a"]
    else:
        G_dot_a = atoms @ ewald["G_vecs"].T
        cos_a = jnp.sum(z[:, None] * jnp.cos(G_dot_a), axis=0)
        sin_a = jnp.sum(z[:, None] * jnp.sin(G_dot_a), axis=0)

    if "sum_z2" in ewald and charges is None:
        q2_sum = _const(float(n_e) + ewald["sum_z2"], dt)
        q_tot = _const(ewald["sum_z"] - float(n_e), dt)
    else:
        q2_sum = _const(float(n_e), dt) + jnp.sum(z ** 2)
        q_tot = jnp.sum(z) - _const(float(n_e), dt)

    v_rec = _const(0.5, dt) * jnp.sum(
        ewald["G_weights"] * ((cos_e - cos_a) ** 2 + (sin_e - sin_a) ** 2 - q2_sum)
    )
    bg_const = _const(-math.pi / (ewald["vol"] * ewald["kappa"] ** 2), dt)
    v_const = _const(0.5, dt) * q2_sum * (_const(ewald["madelung"], dt) - bg_const) + _const(0.5, dt) * (q_tot ** 2) * bg_const
    return v_ee_real + v_en_real + v_nn_real + v_rec + v_const


# Backward-compatible alias
fast_hchain_potential_energy = fast_crystal_potential_energy


def _potential_energy(r, atoms, ewald, charges=None):
    if atoms is None:
        return fast_heg_potential_energy(r, ewald)
    return fast_crystal_potential_energy(r, atoms, ewald, charges=charges)
