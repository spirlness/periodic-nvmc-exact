"""Generalized GPU / mixed-precision Periodic NN-VMC engine (Winner #181 + Production Extensions).

Implements the complete algorithmic stack for periodic neural-network VMC:

1. General 3x3 Non-Orthogonal Bravais Lattices & Heteronuclear Charges Z_I:
   - Supports arbitrary triclinic/fcc/bcc/rhombohedral/hexagonal lattice matrices
     L = [a_1, a_2, a_3] (columns = lattice vectors; 1D diagonal L_diag also
     accepted for full backward compatibility).
   - Exact closed-form Cartesian gradients and Laplacians of C^inf periodic
     trigonometric features and strictly periodic smooth metric distance
     d(s) = sqrt((S^T M S + W^T M W)/(4 pi^2) + eps), S=sin(2 pi s), W=1-cos(2 pi s), M=L^T L.
   - Exact O(N_e N_G) structure-factor 3D Ewald summation with heteronuclear
     charges Z_I, precomputed static ion-ion real-space energy and static ion
     structure factor S_ion(G) = sum_I Z_I exp(i G . R_I).
   - Independent float64 analytic periodic Kato cusp Jastrow satisfying exact
     c_{ee} = +1/2 (anti-parallel), +1/4 (parallel) and c_{eN,I} = -Z_I with
     Z-scaled cusp length b_I = b / Z_I and Z-scaled atomic envelopes.

2. Production Network Depth, Width & Spin-Split Equivariance:
   - Configurable interaction depth L >= 1, stream widths (d1, d2), determinant
     count n_det, and optional FermiNet/DeepSolid spin-split mean pooling
     (3*d1 + 2*d2 channels) alongside legacy unsplit (2*d1 + d2) compatibility.

3. True Mixed Precision & Coordinate/Determinant-Blocked complex128 LU Jacobi Trace:
   - ``float64``    : Reference all-float64 / complex128 pipeline.
   - ``mixed_fp32`` : Production GPU mode — C^inf trunk & Forward-Laplacian
                      activations/tangents in float32 (IEEE FP32 ``highest`` or
                      gated TF32 ``default``), while master weights, coordinates,
                      Ewald, Kato Jastrow, complex128 LU Jacobi trace, MCMC,
                      radial 5*MAD clipping, and curvature solves stay float64.
   - ``pure_fp32``  : Optional ablation mode (all float32 / complex64).

4. Streaming Low-Memory Natural Gradient Optimizers (eliminating 2*N_w*P OOM):
   - ``minsr``            : Exact sample-space realified complex MinSR (default
                            for small/medium N_w; exact ring-sharded multi-GPU).
   - ``streaming_kfac``   : Exact dual-pass micro-batched realified Fubini-Study
                            KFAC with Kronecker factors on all trunk layers and
                            complex Bloch orbital heads + diagonal Fisher on
                            scalars. Optimizer memory is O(sum d^2 + P),
                            strictly O(1) in N_w, with exact pmean multi-GPU.
   - ``streaming_spring`` : Memory-bounded Block-Kaczmarz SPRING with exact
                            Pass-2A global mean-gradient centering and O(m * P)
                            block Jacobian memory.
"""

import math

import numpy as np
from scipy.special import erfc as sp_erfc

import jax

# Enable x64 unconditionally so mixed_fp32 retains float64/complex128 physics & algebra.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax import lax
from jax.flatten_util import ravel_pytree

F64 = jnp.float64
F32 = jnp.float32
REAL = F64

PRECISIONS = ("default", "high", "highest")
DTYPE_MODES = ("float64", "mixed_fp32", "pure_fp32")
OPTIMIZERS = ("minsr", "streaming_kfac", "streaming_spring", "streaming_cgsr")


def resolve_dtypes(mode_or_dtype):
    """Map mode string or dtype into (mode_name, trunk_dtype, phys_dtype)."""
    if isinstance(mode_or_dtype, str):
        key = mode_or_dtype.strip().lower()
        if key in ("float64", "fp64", "f64"):
            return "float64", F64, F64
        if key in ("mixed_fp32", "mixed", "mixed32"):
            return "mixed_fp32", F32, F64
        if key in ("pure_fp32", "float32", "fp32", "f32"):
            return "pure_fp32", F32, F32
        raise ValueError(f"Unknown dtype/mode {mode_or_dtype!r}; expected one of {DTYPE_MODES}")
    dt = jnp.dtype(mode_or_dtype)
    if jnp.finfo(dt).bits == 64:
        return "float64", F64, F64
    return "pure_fp32", F32, F32


def cplx_of(dt):
    return jnp.complex128 if jnp.finfo(dt).bits == 64 else jnp.complex64


def set_precision(precision):
    """Set global XLA matmul precision and clear JIT caches."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    jax.config.update("jax_default_matmul_precision", precision)
    jax.clear_caches()
    return precision


def get_precision():
    return jax.config.jax_default_matmul_precision


def clear_caches():
    try:
        jax.clear_caches()
    except Exception:
        pass


def count_params(params):
    return int(sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params)))


def _const(val, dt):
    return jnp.asarray(val, dt)


def _eps_for_dtype(eps_fp64, dt):
    if jnp.finfo(dt).bits >= 64:
        return jnp.asarray(eps_fp64, dt)
    return jnp.asarray(max(float(eps_fp64), 1e-6), dt)


def _is_trunk_key(k):
    return (
        k in ("w1_in", "b1_in", "w2_in", "b2_in")
        or k.startswith("w1_l")
        or k.startswith("b1_l")
        or k.startswith("w2_l")
        or k.startswith("b2_l")
    )


def _infer_n_layers(params):
    n = 0
    while f"w1_l{n + 1}" in params:
        n += 1
    if n < 1:
        raise ValueError("params must contain at least one interaction layer 'w1_l1'")
    return n


def _is_spin_split(params):
    d1 = params["w1_in"].shape[-1]
    d2 = params["w2_in"].shape[-1]
    in_dim = params["w1_l1"].shape[0]
    if in_dim == 3 * d1 + 2 * d2:
        return True
    if in_dim == 2 * d1 + d2:
        return False
    raise ValueError(f"Unexpected w1_l1 input dim {in_dim} for d1={d1}, d2={d2}")


def _cast_trunk_params(params, trunk_dtype):
    out = dict(params)
    for k, v in params.items():
        if _is_trunk_key(k) and v.dtype != trunk_dtype:
            out[k] = v.astype(trunk_dtype)
    return out


# =============================================================================
# 1. General 3x3 Lattice Geometry & O(N_e N_G) Heteronuclear Ewald Hamiltonian
# =============================================================================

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


def build_ewald_params(lattice, n_real=2, n_rec=3, kappa=None, dtype=REAL,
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
    so skewed cells never miss low-energy reciprocal shells.
    """
    L_mat = as_lattice_matrix_np(lattice)
    L_inv = np.linalg.inv(L_mat)
    B_mat = 2.0 * np.pi * L_inv.T
    vol = float(abs(np.linalg.det(L_mat)))
    a_norms = np.linalg.norm(L_mat, axis=0)
    twist = np.asarray(twist_frac, dtype=np.float64)

    k_fermi = ((6.0 * math.pi ** 2 * max(int(n_orb), 1)) / vol) ** (1.0 / 3.0)
    k_cut = 1.8 * k_fermi
    n_max = np.maximum(3, np.ceil(k_cut * a_norms / (2.0 * np.pi) + np.abs(twist) + 1.0).astype(int))
    while int(np.prod(2 * n_max + 1)) < 2 * int(n_orb):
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

    i_idx, j_idx = jnp.triu_indices(n_e, 1)
    dr_w = min_image_displacement(r[i_idx] - r[j_idx], L_mat)
    diff = dr_w[:, None, :] + ewald["R_vecs"]
    dist = jnp.linalg.norm(diff, axis=-1)
    safe = jnp.where(dist > eps, dist, jnp.ones((), dt))
    v_real = jnp.sum(jnp.where(dist > eps, lax.erfc(kappa * safe) / safe, jnp.zeros((), dt)))

    G_dot_r = r @ ewald["G_vecs"].T
    cos_G = jnp.sum(jnp.cos(G_dot_r), axis=0)
    sin_G = jnp.sum(jnp.sin(G_dot_r), axis=0)
    v_rec = _const(0.5, dt) * jnp.sum(ewald["G_weights"] * (cos_G ** 2 + sin_G ** 2 - _const(n_e, dt)))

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

    i_idx, j_idx = jnp.triu_indices(n_e, 1)
    dr_ee_w = min_image_displacement(r[i_idx] - r[j_idx], L_mat)
    dist_ee = jnp.linalg.norm(dr_ee_w[:, None, :] + ewald["R_vecs"], axis=-1)
    safe_ee = jnp.where(dist_ee > eps, dist_ee, jnp.ones((), dt))
    v_ee_real = jnp.sum(jnp.where(dist_ee > eps, lax.erfc(kappa * safe_ee) / safe_ee, jnp.zeros((), dt)))

    dr_en_w = min_image_displacement(r[:, None, :] - atoms[None, :, :], L_mat)
    dist_en = jnp.linalg.norm(dr_en_w[:, :, None, :] + ewald["R_vecs"], axis=-1)
    safe_en = jnp.where(dist_en > eps, dist_en, jnp.ones((), dt))
    en_erfc = jnp.sum(jnp.where(dist_en > eps, lax.erfc(kappa * safe_en) / safe_en, jnp.zeros((), dt)), axis=-1)
    v_en_real = -jnp.sum(en_erfc * z[None, :])

    if "v_nn_real" in ewald and charges is None:
        v_nn_real = ewald["v_nn_real"]
    else:
        if n_a >= 2:
            i_a, j_a = jnp.triu_indices(n_a, 1)
            dr_nn_w = min_image_displacement(atoms[i_a] - atoms[j_a], L_mat)
            dist_nn = jnp.linalg.norm(dr_nn_w[:, None, :] + ewald["R_vecs"], axis=-1)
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


# =============================================================================
# 2. C^inf Smooth Periodic Geometry, Heteronuclear Kato Cusp & Production Trunk
# =============================================================================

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
    L_mat, L_inv, L_inv_T, M, G = _lattice_tensors(L, dt)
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
    d = jnp.sqrt(d_sq + eps_reg)

    # q_gamma = (1/2) d(d_sq)/ds_gamma = (1/(2*pi)) * [ (M S)_gamma C_gamma + (M W)_gamma S_gamma ]
    q = inv_2pi * (MS * C + MW * S)
    g_d = (q @ L_inv) / d[..., None]
    g_d_sq = jnp.sum(g_d ** 2, axis=-1)

    # (1/2) lap_r(d_sq) = sum_{a,b} (M_{ab} G_{ab}) (C_a C_b + S_a S_b)
    #                     + sum_a G_{aa} [ (M W)_a C_a - (M S)_a S_a ]
    MG = M * G
    G_diag = jnp.diag(G)
    half_lap_dsq = (
        jnp.einsum("...a,ab,...b->...", C, MG, C)
        + jnp.einsum("...a,ab,...b->...", S, MG, S)
        + jnp.sum(G_diag * (MW * C - MS * S), axis=-1)
    )
    lap_d = (half_lap_dsq - g_d_sq) / d
    return s, d_sq, d, g_d, g_d_sq, lap_d


def ref_periodic_sin_cos_dist(dr, L):
    dt = dr.dtype
    _, _, L_inv_T, M, _ = _lattice_tensors(L, dt)
    s = dr @ L_inv_T
    ang = _const(2.0 * math.pi, dt) * s
    sin_a = jnp.sin(ang)
    omc_a = _const(1.0, dt) - jnp.cos(ang)
    inv_4pi2 = _const(1.0 / (4.0 * math.pi * math.pi), dt)
    d_sq = inv_4pi2 * (
        jnp.sum(sin_a * (sin_a @ M), axis=-1)
        + jnp.sum(omc_a * (omc_a @ M), axis=-1)
    )
    return sin_a, omc_a, d_sq


def ref_smooth_kato_jastrow_ee(r, n_up, L, alpha_para, alpha_anti, eps_reg=1e-12, phys_dtype=None):
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    r = r.astype(dt)
    alpha_para = jnp.asarray(alpha_para, dt)
    alpha_anti = jnp.asarray(alpha_anti, dt)
    eps = _eps_for_dtype(eps_reg, dt)

    n_e = r.shape[0]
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
                               eps_reg=1e-12, phys_dtype=None):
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

    dr = r[:, None, :] - atoms[None, :, :]
    _, _, d_sq = ref_periodic_sin_cos_dist(dr, L)
    d = jnp.sqrt(d_sq + eps)
    b_base = jnp.abs(beta) + _const(1e-3, dt)
    b_i = b_base / jnp.maximum(z_arr, _const(1e-6, dt))  # (n_a,)
    return jnp.sum(z_arr[None, :] * (b_i[None, :] ** 2) / (b_i[None, :] + d))


def init_ref_params(key, n_e, n_up, d1=24, d2=12, n_det=4, has_atoms=False,
                    dtype=REAL, n_layers=2, spin_split=False, has_z_feature=False):
    """Initialize periodic equivariant NN-VMC parameters for arbitrary depth & width.

    Defaults (d1=24, d2=12, n_det=4, n_layers=2, spin_split=False, has_z_feature=False)
    reproduce the exact legacy parameter dictionary and count of ``benchmark_core.py``.
    """
    key = jnp.asarray(key)
    n_layers = int(n_layers)
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    in_1e = 6 + ((8 if has_z_feature else 7) if has_atoms else 0)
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
        "orb_dn_re": rnd(k_orb[2], (n_det, n_e - n_up, d1), 0.15 * sc(d1)),
        "orb_dn_im": rnd(k_orb[3], (n_det, n_e - n_up, d1), 0.15 * sc(d1)),
        "bf_shift": rnd(k_orb[4], (d1, 3), 0.05 * sc(d1)),
        "det_w_re": jnp.ones((n_det,), dtype=dtype) / n_det,
        "det_w_im": jnp.zeros((n_det,), dtype=dtype),
        "alpha_para": _const(0.6, dtype),
        "alpha_anti": _const(0.6, dtype),
        "beta_en": _const(0.8, dtype),
        "env_scale": _const(0.25, dtype),
    })
    return params


def _has_z_feature(params, has_atoms):
    if not has_atoms:
        return False
    return int(params["w1_in"].shape[0]) == 14


def _compute_f1_f2(r_t, L_t, n_up, atoms_t=None, charges_t=None, include_z=False):
    dt = r_t.dtype
    n_e = r_t.shape[0]
    _, _, L_inv_T, _, _ = _lattice_tensors(L_t, dt)
    ang1 = 2.0 * jnp.pi * (r_t @ L_inv_T)
    f1 = jnp.concatenate([jnp.sin(ang1), 1.0 - jnp.cos(ang1)], axis=-1)
    if atoms_t is not None:
        sin_en, omc_en, dsq_en = ref_periodic_sin_cos_dist(r_t[:, None, :] - atoms_t[None, :, :], L_t)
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

    sin_ee, omc_ee, dsq_ee = ref_periodic_sin_cos_dist(r_t[:, None, :] - r_t[None, :, :], L_t)
    d_sm_ee = jnp.sqrt(dsq_ee + _const(0.04, dt))
    spins = jnp.arange(n_e) < n_up
    same_sp = (spins[:, None] == spins[None, :]).astype(dt)[..., None]
    f2 = jnp.concatenate([sin_ee, omc_ee, d_sm_ee[..., None], same_sp], axis=-1)
    return f1, f2


def _pool_cat_1e(h1, h2, n_up, spin_split):
    if not spin_split:
        h1_mean = jnp.broadcast_to(jnp.mean(h1, axis=0, keepdims=True), h1.shape)
        return jnp.concatenate([h1, h1_mean, jnp.mean(h2, axis=1)], axis=-1)
    h1_up_m = jnp.broadcast_to(jnp.mean(h1[:n_up], axis=0, keepdims=True), h1.shape)
    h1_dn_m = jnp.broadcast_to(jnp.mean(h1[n_up:], axis=0, keepdims=True), h1.shape)
    h2_up_m = jnp.mean(h2[:, :n_up], axis=1)
    h2_dn_m = jnp.mean(h2[:, n_up:], axis=1)
    return jnp.concatenate([h1, h1_up_m, h1_dn_m, h2_up_m, h2_dn_m], axis=-1)


def ref_compute_h1(params, r, L, n_up, atoms=None, charges=None, trunk_dtype=None,
                   z_hooks=None, return_acts=False):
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

    f1, f2 = _compute_f1_f2(r_t, L_t, n_up, atoms_t=atoms_t, charges_t=charges_t, include_z=include_z)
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
                             atoms=None, charges=None, phys_dtype=None, z_hooks=None):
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
        z_arr = _normalize_charges(atoms_p, charges, dt)
        _, _, dsq_en = ref_periodic_sin_cos_dist(r_p[:, None, :] - atoms_p[None, :, :], L_p)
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

    if return_acts:
        h1, acts = ref_compute_h1(
            params, r, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, z_hooks=z_hooks, return_acts=True,
        )
        acts["orb_up_re"] = h1[:n_up].astype(pdt)
        acts["orb_up_im"] = h1[:n_up].astype(pdt)
        acts["orb_dn_re"] = h1[n_up:].astype(pdt)
        acts["orb_dn_im"] = h1[n_up:].astype(pdt)
    else:
        h1 = ref_compute_h1(
            params, r, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, z_hooks=z_hooks, return_acts=False,
        )
        acts = None

    A_up, A_dn = ref_build_bloch_matrices(
        params, r, h1, kvecs_up, kvecs_dn, L, n_up,
        atoms=atoms, charges=charges, phys_dtype=pdt, z_hooks=z_hooks,
    )
    su, lu = jnp.linalg.slogdet(A_up)
    sd, ld = jnp.linalg.slogdet(A_dn)
    ldet = (lu + ld) + jnp.log(su * sd)
    dw = (params["det_w_re"].astype(pdt) + 1j * params["det_w_im"].astype(pdt)).astype(cdt)
    mre = jnp.max(jnp.real(ldet))
    log_slater = mre + jnp.log(jnp.sum(dw * jnp.exp(ldet - mre)))
    jast = ref_smooth_kato_jastrow_ee(
        r, n_up, L, params["alpha_para"], params["alpha_anti"], phys_dtype=pdt
    )
    if atoms is not None:
        jast = jast + ref_smooth_kato_jastrow_en(
            r, atoms, L, charges=charges, beta=params["beta_en"], phys_dtype=pdt
        )
    out = (log_slater + jast).astype(cdt)
    if return_acts:
        return out, acts
    return out


# =============================================================================
# 3. Analytic Pair-Sparse Forward Laplacian + Coordinate-Blocked complex128 LU
# =============================================================================

def _analytical_kato_jastrow(r, n_up, atoms, L, alpha_para, alpha_anti, beta_en,
                             charges=None, eps_reg=1e-12, phys_dtype=None):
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
    dr_ee = r[:, None, :] - r[None, :, :]
    _, L_inv, L_inv_T, M, G = _lattice_tensors(L, dt)
    s_ee = dr_ee @ L_inv_T
    theta_ee = _const(2.0 * math.pi, dt) * s_ee
    S_ee = jnp.sin(theta_ee)
    C_ee = jnp.cos(theta_ee)
    W_ee = _const(1.0, dt) - C_ee
    MS_ee = S_ee @ M
    MW_ee = W_ee @ M
    inv_4pi2 = _const(1.0 / (4.0 * math.pi * math.pi), dt)
    inv_2pi = _const(1.0 / (2.0 * math.pi), dt)
    dsq_ee = inv_4pi2 * (jnp.sum(S_ee * MS_ee, axis=-1) + jnp.sum(W_ee * MW_ee, axis=-1))
    d_ee = jnp.sqrt(jnp.where(eye, jnp.ones((), dt), dsq_ee + eps))

    q_ee = inv_2pi * (MS_ee * C_ee + MW_ee * S_ee)
    g_d_ee = (q_ee @ L_inv) / d_ee[:, :, None]
    g_d_sq = jnp.sum(g_d_ee ** 2, axis=-1)
    MG = M * G
    G_diag = jnp.diag(G)
    half_lap_ee = (
        jnp.einsum("ija,ab,ijb->ij", C_ee, MG, C_ee)
        + jnp.einsum("ija,ab,ijb->ij", S_ee, MG, S_ee)
        + jnp.sum(G_diag * (MW_ee * C_ee - MS_ee * S_ee), axis=-1)
    )
    lap_d_ee = (half_lap_ee - g_d_sq) / d_ee

    spins = jnp.arange(n_e) < n_up
    same_spin = spins[:, None] == spins[None, :]
    c_mat = jnp.where(same_spin, _const(0.25, dt), _const(0.50, dt))
    a_mat = jnp.where(same_spin, jnp.abs(alpha_para) + _const(1e-3, dt), jnp.abs(alpha_anti) + _const(1e-3, dt))

    denom = a_mat + d_ee
    u_mat = -c_mat * (a_mat ** 2) / denom
    u_prime = c_mat * (a_mat ** 2) / (denom ** 2)
    u_pprime = -2.0 * c_mat * (a_mat ** 2) / (denom ** 3)

    val_ee = _const(0.5, dt) * jnp.sum(jnp.where(~eye, u_mat, zero))
    grad_ee = jnp.sum(jnp.where(~eye[:, :, None], u_prime[:, :, None] * g_d_ee, zero), axis=1)
    lap_ee = jnp.sum(jnp.where(~eye, u_pprime * g_d_sq + u_prime * lap_d_ee, zero))

    if atoms is not None:
        atoms = atoms.astype(dt)
        z_arr = _normalize_charges(atoms, charges, dt)
        dr_en = r[:, None, :] - atoms[None, :, :]
        _, _, d_en, g_d_en, g_en_sq, lap_d_en = _periodic_metric_dist_and_derivs(dr_en, L, eps)
        b_base = jnp.abs(beta_en) + _const(1e-3, dt)
        b_i = b_base / jnp.maximum(z_arr, _const(1e-6, dt))
        zb2 = z_arr * (b_i ** 2)
        denom_en = b_i[None, :] + d_en
        v_en = zb2[None, :] / denom_en
        v_prime = -zb2[None, :] / (denom_en ** 2)
        v_pprime = 2.0 * zb2[None, :] / (denom_en ** 3)
        return (val_ee + jnp.sum(v_en),
                grad_ee + jnp.sum(v_prime[:, :, None] * g_d_en, axis=1),
                lap_ee + jnp.sum(v_pprime * g_en_sq + v_prime * lap_d_en))
    return val_ee, grad_ee, lap_ee


def _env_derivs(r, atoms, L, env_scale, charges=None, phys_dtype=None):
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    r = r.astype(dt)
    L = jnp.asarray(L, dtype=dt)
    n_e = r.shape[0]
    if atoms is None:
        return jnp.ones((n_e,), dtype=dt), jnp.zeros((n_e, 3), dtype=dt), jnp.zeros((n_e,), dtype=dt)
    atoms = atoms.astype(dt)
    z_arr = _normalize_charges(atoms, charges, dt)
    alpha_a = _const(0.8, dt) * z_arr
    dr = r[:, None, :] - atoms[None, :, :]
    _, _, D, g_D, g_D_sq, lap_D = _periodic_metric_dist_and_derivs(dr, L, _const(0.05, dt))
    exp_term = jnp.exp(-alpha_a[None, :] * D)
    sc = jnp.abs(jnp.asarray(env_scale, dt))
    return (
        1.0 + sc * jnp.sum(exp_term, axis=-1),
        sc * jnp.sum((-alpha_a[None, :, None]) * exp_term[:, :, None] * g_D, axis=1),
        sc * jnp.sum(exp_term * ((alpha_a[None, :] ** 2) * g_D_sq - alpha_a[None, :] * lap_D), axis=-1),
    )


def _f1_and_derivs(r, L, atoms, charges=None, include_z=False):
    """Exact closed-form 1-electron features, Jacobian, and Laplacian for arbitrary 3x3 L & Z_I."""
    dt = r.dtype
    _, L_inv, L_inv_T, _, _ = _lattice_tensors(L, dt)
    K = _const(2.0 * math.pi, dt) * L_inv          # (3, 3): K[alpha, b] = d(2*pi*s_alpha)/dr_b
    K_row_sq = jnp.sum(K ** 2, axis=-1)            # (3,)

    s1 = r @ L_inv_T
    ang1 = 2.0 * jnp.pi * s1
    sin1, cos1 = jnp.sin(ang1), jnp.cos(ang1)
    omc1 = 1.0 - cos1
    v_self = jnp.concatenate([sin1, omc1], axis=-1)
    J_self = jnp.concatenate([
        cos1[:, :, None] * K[None, :, :],
        sin1[:, :, None] * K[None, :, :],
    ], axis=1)                                     # (n_e, 6, 3)
    L_self = jnp.concatenate([
        -sin1 * K_row_sq[None, :],
        cos1 * K_row_sq[None, :],
    ], axis=-1)                                    # (n_e, 6)
    if atoms is None:
        return v_self, J_self, L_self

    dr_en = r[:, None, :] - atoms[None, :, :]
    s_en, _, d_sm, g_d, g_d_sq, lap_d = _periodic_metric_dist_and_derivs(dr_en, L, _const(0.05, dt))
    ang_en = 2.0 * jnp.pi * s_en
    sin_en, cos_en = jnp.sin(ang_en), jnp.cos(ang_en)
    omc_en = 1.0 - cos_en

    u = jnp.exp(-d_sm)                             # (n_e, n_a)
    g_u = -u[:, :, None] * g_d                     # (n_e, n_a, 3)
    lap_u = u * (g_d_sq - lap_d)                   # (n_e, n_a)

    Z_den = jnp.sum(u, axis=1) + _const(1e-8, dt)  # (n_e,)
    g_Z = jnp.sum(g_u, axis=1)                     # (n_e, 3)
    lap_Z = jnp.sum(lap_u, axis=1)                 # (n_e,)

    q_parts = [sin_en, omc_en, d_sm[:, :, None]]
    Jq_parts = [
        cos_en[:, :, :, None] * K[None, None, :, :],
        sin_en[:, :, :, None] * K[None, None, :, :],
        g_d[:, :, None, :],
    ]
    Lq_parts = [
        -sin_en * K_row_sq[None, None, :],
        cos_en * K_row_sq[None, None, :],
        lap_d[:, :, None],
    ]
    if include_z:
        z_arr = _normalize_charges(atoms, charges, dt)
        z_norm = z_arr / jnp.maximum(jnp.max(z_arr), _const(1.0, dt))
        n_e, n_a = r.shape[0], atoms.shape[0]
        q_parts.append(jnp.broadcast_to(z_norm[None, :, None], (n_e, n_a, 1)))
        Jq_parts.append(jnp.zeros((n_e, n_a, 1, 3), dtype=dt))
        Lq_parts.append(jnp.zeros((n_e, n_a, 1), dtype=dt))

    q = jnp.concatenate(q_parts, axis=-1)
    J_q = jnp.concatenate(Jq_parts, axis=2)
    L_q = jnp.concatenate(Lq_parts, axis=-1)

    N_val = jnp.einsum("ia,iac->ic", u, q)
    g_N = jnp.einsum("iab,iac->icb", g_u, q) + jnp.einsum("ia,iacb->icb", u, J_q)
    lap_N = (jnp.einsum("ia,iac->ic", lap_u, q)
             + 2.0 * jnp.einsum("iab,iacb->ic", g_u, J_q)
             + jnp.einsum("ia,iac->ic", u, L_q))

    inv_Z = 1.0 / Z_den
    v_en = N_val * inv_Z[:, None]
    J_en = (g_N - v_en[:, :, None] * g_Z[:, None, :]) * inv_Z[:, None, None]
    L_en = (lap_N - v_en * lap_Z[:, None] - 2.0 * jnp.einsum("icb,ib->ic", J_en, g_Z)) * inv_Z[:, None]

    return (jnp.concatenate([v_self, v_en], axis=-1),
            jnp.concatenate([J_self, J_en], axis=1),
            jnp.concatenate([L_self, L_en], axis=-1))


def _f2_and_derivs(dr_ee, same_spin, L):
    """Exact closed-form 2-electron features, Jacobian, and Laplacian for arbitrary 3x3 L."""
    n_e = dr_ee.shape[0]
    dt = dr_ee.dtype
    zero = jnp.zeros((), dt)
    _, L_inv, _, _, _ = _lattice_tensors(L, dt)
    K = _const(2.0 * math.pi, dt) * L_inv
    K_row_sq = jnp.sum(K ** 2, axis=-1)

    s_ee, _, d_sm, g_d, _, lap_d = _periodic_metric_dist_and_derivs(dr_ee, L, _const(0.04, dt))
    ang = 2.0 * jnp.pi * s_ee
    sin_ee, cos_ee = jnp.sin(ang), jnp.cos(ang)
    omc_ee = 1.0 - cos_ee
    v_f2 = jnp.concatenate([sin_ee, omc_ee, d_sm[..., None], same_spin[..., None]], axis=-1)

    J_f2 = jnp.concatenate([
        cos_ee[:, :, :, None] * K[None, None, :, :],
        sin_ee[:, :, :, None] * K[None, None, :, :],
        g_d[:, :, None, :],
        jnp.zeros((n_e, n_e, 1, 3), dtype=dt),
    ], axis=2)
    L_f2 = jnp.concatenate([
        -sin_ee * K_row_sq[None, None, :],
        cos_ee * K_row_sq[None, None, :],
        lap_d[..., None],
        jnp.zeros((n_e, n_e, 1), dtype=dt),
    ], axis=-1)
    eye = jnp.eye(n_e, dtype=bool)
    return (v_f2,
            jnp.where(eye[:, :, None, None], zero, J_f2),
            jnp.where(eye[:, :, None], zero, L_f2))


def _forward_laplacian_trunk(params, r, L, n_up, atoms=None, charges=None, trunk_dtype=None):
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

    inv_ne = _const(1.0 / n_e, dt)
    inv_up = _const(1.0 / max(n_up, 1), dt)
    inv_dn = _const(1.0 / max(n_dn, 1), dt)
    zero = jnp.zeros((), dt)
    eye = jnp.eye(n_e, dtype=bool)
    mask_up = (jnp.arange(n_e) < n_up).astype(dt)
    mask_dn = (jnp.arange(n_e) >= n_up).astype(dt)

    v_f1, J_f1, L_f1 = _f1_and_derivs(r_t, L_t, atoms_t, charges=charges_t, include_z=include_z)
    dr_ee = r_t[:, None, :] - r_t[None, :, :]
    spins = jnp.arange(n_e) < n_up
    same_spin = (spins[:, None] == spins[None, :]).astype(dt)
    v_f2, J_f2, L_f2 = _f2_and_derivs(dr_ee, same_spin, L_t)

    # Input projections
    vh1 = jnp.tanh(v_f1 @ pt["w1_in"] + pt["b1_in"])
    t1_p = 1.0 - vh1 ** 2
    t1_pp = -2.0 * vh1 * t1_p
    J_a1 = jnp.einsum("icd,cf->ifd", J_f1, pt["w1_in"])
    J_h1_loc = t1_p[:, :, None] * J_a1                                  # (n_e, d1, 3) diagonal in (i, m)
    lap_h1 = t1_p * (L_f1 @ pt["w1_in"]) + t1_pp * jnp.sum(J_a1 ** 2, axis=-1)

    vh2 = jnp.tanh(v_f2 @ pt["w2_in"] + pt["b2_in"])
    t2_p = 1.0 - vh2 ** 2
    t2_pp = -2.0 * vh2 * t2_p
    J_a2 = jnp.einsum("ijcd,cf->ijfd", J_f2, pt["w2_in"])
    J_h2 = jnp.where(eye[:, :, None, None], zero, t2_p[:, :, :, None] * J_a2)
    L_h2 = jnp.where(eye[:, :, None], zero,
                     t2_p * (L_f2 @ pt["w2_in"]) + t2_pp * jnp.sum(J_a2 ** 2, axis=-1))

    grad_h1 = None  # materialized starting after Layer 1

    for idx in range(n_layers):
        lnum = idx + 1
        w1 = pt[f"w1_l{lnum}"]
        b1 = pt[f"b1_l{lnum}"]

        if not spin_split:
            w_self = w1[:d1]
            w_h1m = w1[d1:2 * d1]
            w_h2m = w1[2 * d1:]

            vh1_m = jnp.broadcast_to(jnp.mean(vh1, axis=0, keepdims=True), vh1.shape)
            lh1_m = jnp.broadcast_to(jnp.mean(lap_h1, axis=0, keepdims=True), lap_h1.shape)
            vh2_m = jnp.mean(vh2, axis=1)
            lh2_m = (2.0 * inv_ne) * jnp.sum(L_h2, axis=1)

            v_c = jnp.concatenate([vh1, vh1_m, vh2_m], axis=-1)
            l_c = jnp.concatenate([lap_h1, lh1_m, lh2_m], axis=-1)
            res1 = jnp.tanh(v_c @ w1 + b1)
            tz_p = 1.0 - res1 ** 2
            tz_pp = -2.0 * res1 * tz_p

            Jh2_w = jnp.einsum("imca,cd->imda", J_h2, w_h2m)
            if idx == 0:
                gz_diag = jnp.einsum("ica,cd->ida", J_h1_loc, w_self)
                gz_h1m = jnp.einsum("mca,cd->mda", J_h1_loc * inv_ne, w_h1m)
                gz_diag_tot = gz_diag + jnp.sum(Jh2_w, axis=1) * inv_ne
                gz = (gz_h1m[None, :, :, :] - Jh2_w * inv_ne
                      + eye[:, :, None, None] * gz_diag_tot[:, None, :, :])
                grad_h1 = eye[:, :, None, None] * J_h1_loc[:, None, :, :] + tz_p[:, None, :, None] * gz
            else:
                gh1_m_vec = jnp.mean(grad_h1, axis=0)
                gz_self = jnp.einsum("imca,cd->imda", grad_h1, w_self)
                gz_h1m = jnp.einsum("mca,cd->mda", gh1_m_vec, w_h1m)
                gz = (gz_self + gz_h1m[None, :, :, :] - Jh2_w * inv_ne
                      + eye[:, :, None, None] * (jnp.sum(Jh2_w, axis=1) * inv_ne)[:, None, :, :])
                grad_h1 = grad_h1 + tz_p[:, None, :, None] * gz
        else:
            # FermiNet / DeepSolid spin-split equivariant pooling: [h1, h1_up, h1_dn, h2_up, h2_dn]
            w_self = w1[:d1]
            w_h1u = w1[d1:2 * d1]
            w_h1d = w1[2 * d1:3 * d1]
            w_h2u = w1[3 * d1:3 * d1 + d2]
            w_h2d = w1[3 * d1 + d2:]

            vh1_u = jnp.broadcast_to(jnp.mean(vh1[:n_up], axis=0, keepdims=True), vh1.shape)
            vh1_d = jnp.broadcast_to(jnp.mean(vh1[n_up:], axis=0, keepdims=True), vh1.shape)
            lh1_u = jnp.broadcast_to(jnp.mean(lap_h1[:n_up], axis=0, keepdims=True), lap_h1.shape)
            lh1_d = jnp.broadcast_to(jnp.mean(lap_h1[n_up:], axis=0, keepdims=True), lap_h1.shape)
            vh2_u = jnp.mean(vh2[:, :n_up], axis=1)
            vh2_d = jnp.mean(vh2[:, n_up:], axis=1)
            lh2_u = (2.0 * inv_up) * jnp.sum(L_h2[:, :n_up], axis=1)
            lh2_d = (2.0 * inv_dn) * jnp.sum(L_h2[:, n_up:], axis=1)

            v_c = jnp.concatenate([vh1, vh1_u, vh1_d, vh2_u, vh2_d], axis=-1)
            l_c = jnp.concatenate([lap_h1, lh1_u, lh1_d, lh2_u, lh2_d], axis=-1)
            res1 = jnp.tanh(v_c @ w1 + b1)
            tz_p = 1.0 - res1 ** 2
            tz_pp = -2.0 * res1 * tz_p

            Jh2_wu = jnp.einsum("imca,cd->imda", J_h2, w_h2u)
            Jh2_wd = jnp.einsum("imca,cd->imda", J_h2, w_h2d)
            off_h2 = (-inv_up) * (Jh2_wu * mask_up[None, :, None, None]) + (-inv_dn) * (Jh2_wd * mask_dn[None, :, None, None])
            diag_h2 = inv_up * jnp.sum(Jh2_wu[:, :n_up], axis=1) + inv_dn * jnp.sum(Jh2_wd[:, n_up:], axis=1)

            if idx == 0:
                gz_diag = jnp.einsum("ica,cd->ida", J_h1_loc, w_self)
                gz_h1u = jnp.einsum("mca,cd->mda", J_h1_loc * (inv_up * mask_up[:, None, None]), w_h1u)
                gz_h1d = jnp.einsum("mca,cd->mda", J_h1_loc * (inv_dn * mask_dn[:, None, None]), w_h1d)
                gz = ((gz_h1u + gz_h1d)[None, :, :, :] + off_h2
                      + eye[:, :, None, None] * (gz_diag + diag_h2)[:, None, :, :])
                grad_h1 = eye[:, :, None, None] * J_h1_loc[:, None, :, :] + tz_p[:, None, :, None] * gz
            else:
                gh1_u_vec = jnp.mean(grad_h1[:n_up], axis=0)
                gh1_d_vec = jnp.mean(grad_h1[n_up:], axis=0)
                gz_self = jnp.einsum("imca,cd->imda", grad_h1, w_self)
                gz_h1u = jnp.einsum("mca,cd->mda", gh1_u_vec, w_h1u)
                gz_h1d = jnp.einsum("mca,cd->mda", gh1_d_vec, w_h1d)
                gz = (gz_self + (gz_h1u + gz_h1d)[None, :, :, :] + off_h2
                      + eye[:, :, None, None] * diag_h2[:, None, :, :])
                grad_h1 = grad_h1 + tz_p[:, None, :, None] * gz

        vh1 = vh1 + res1
        lap_h1 = lap_h1 + tz_p * (l_c @ w1) + tz_pp * jnp.sum(gz ** 2, axis=(1, 3))

        if idx < n_layers - 1:
            w2 = pt[f"w2_l{lnum}"]
            b2 = pt[f"b2_l{lnum}"]
            res2 = jnp.tanh(vh2 @ w2 + b2)
            ta2_p = 1.0 - res2 ** 2
            ta2_pp = -2.0 * res2 * ta2_p
            Ja2 = jnp.einsum("ijcd,cf->ijfd", J_h2, w2)
            vh2 = vh2 + res2
            J_h2 = jnp.where(eye[:, :, None, None], zero, J_h2 + ta2_p[:, :, :, None] * Ja2)
            L_h2 = jnp.where(eye[:, :, None], zero,
                             L_h2 + ta2_p * (L_h2 @ w2) + ta2_pp * jnp.sum(Ja2 ** 2, axis=-1))

    return vh1, grad_h1, lap_h1


def _spin_bloch_derivs(r, h1, grad_h1, lap_h1, orb_re, orb_im, bf_shift, kvecs,
                       v_env, grad_env, lap_env, offset, n_sigma, has_atoms,
                       phys_dtype=None, coord_block_size=16, scan_dets=False):
    """Exact coordinate-blocked complex128 LU Jacobi trace (Manuscript Sec. 2.3 Eq. 6-7)."""
    n_e = r.shape[0]
    n_coords = 3 * n_e
    n_det = orb_re.shape[0]
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    cdt = cplx_of(dt)

    idx_s = jnp.arange(offset, offset + n_sigma)
    h_s = h1[idx_s].astype(dt)
    lh_s = lap_h1[idx_s].astype(dt)
    r_s = r[idx_s].astype(dt)
    kv = kvecs.astype(dt)
    bf = bf_shift.astype(dt)
    w_mat = (orb_re.astype(dt) + 1j * orb_im.astype(dt)).astype(cdt)

    M = _const(1.0, cdt) + jnp.einsum("id,kjd->kij", h_s.astype(cdt), w_mat)
    lap_M = jnp.einsum("id,kjd->kij", lh_s.astype(cdt), w_mat)

    r_eff = r_s + h_s @ bf
    lap_r_eff = lh_s @ bf
    theta = r_eff @ kv.T
    phase = jnp.exp(1j * theta).astype(cdt)
    lap_theta = lap_r_eff @ kv.T
    T = M * phase[None, :, :]

    if has_atoms:
        env_s = v_env[idx_s].astype(dt)
        genv_s = grad_env[idx_s].astype(dt)
        lenv_s = lap_env[idx_s].astype(dt)
        A = T * env_s[None, :, None]
    else:
        env_s = genv_s = lenv_s = None
        A = T

    sign, logabs = jnp.linalg.slogdet(A)
    log_det = logabs + jnp.log(sign)
    lu_all, piv_all = jax.vmap(jax.scipy.linalg.lu_factor)(A)

    gh_s_flat = grad_h1[idx_s].transpose(0, 1, 3, 2).reshape(n_sigma, n_coords, h1.shape[-1])
    if coord_block_size is None or int(coord_block_size) <= 0 or int(coord_block_size) >= n_coords:
        C_d = n_coords
    else:
        C_d = int(coord_block_size)
    n_blocks = (n_coords + C_d - 1) // C_d
    n_pad = n_blocks * C_d
    pad_len = n_pad - n_coords
    gh_s_pad = jnp.pad(gh_s_flat, ((0, 0), (0, pad_len), (0, 0))) if pad_len > 0 else gh_s_flat
    gh_blocks = gh_s_pad.reshape(n_sigma, n_blocks, C_d, h1.shape[-1]).transpose(1, 0, 2, 3)

    coord_idx = jnp.arange(n_pad)
    valid_blocks = (coord_idx < n_coords).reshape(n_blocks, C_d)
    coord_m_blocks = (coord_idx // 3).reshape(n_blocks, C_d)
    coord_a_blocks = (coord_idx % 3).reshape(n_blocks, C_d)
    arange3 = jnp.arange(3)
    arange_s = jnp.arange(n_sigma)

    def _compute_coord_kinematics(gh_blk, cm_blk, ca_blk, valid_blk):
        gh_p = gh_blk.astype(dt)
        is_self = (cm_blk[None, :] == idx_s[:, None]) & valid_blk[None, :]
        eye_a = (ca_blk[None, :, None] == arange3[None, None, :]).astype(dt)
        grad_r_eff_blk = jnp.einsum("icd,db->icb", gh_p, bf) + is_self[:, :, None].astype(dt) * eye_a
        grad_theta_blk = jnp.einsum("icb,jb->ijc", grad_r_eff_blk, kv)
        vf = valid_blk.astype(dt)
        gsq_blk = jnp.einsum("ijc,ijc,c->ij", grad_theta_blk, grad_theta_blk, vf)
        if has_atoms:
            genv_blk = jnp.where(is_self, genv_s[arange_s[:, None], ca_blk[None, :]], jnp.zeros((), dt))
        else:
            genv_blk = None
        return gh_p.astype(cdt), grad_theta_blk, gsq_blk, genv_blk, vf

    if not scan_dets:
        def coord_scan_body(acc, blk_in):
            gsq_acc, cmp_acc, cte_acc, trb2_acc = acc
            gh_blk, cm_blk, ca_blk, valid_blk = blk_in
            gh_c, grad_theta_blk, gsq_blk, genv_blk, vf = _compute_coord_kinematics(
                gh_blk, cm_blk, ca_blk, valid_blk
            )
            grad_M_blk = jnp.einsum("icd,kjd->kijc", gh_c, w_mat)
            cmp_blk = jnp.einsum("kijc,ijc,c->kij", grad_M_blk, grad_theta_blk, vf)
            grad_T_blk = phase[None, :, :, None] * (
                grad_M_blk + 1j * M[:, :, :, None] * grad_theta_blk[None, :, :, :]
            )
            if has_atoms:
                grad_A_blk = (grad_T_blk * env_s[None, :, None, None]
                              + T[:, :, :, None] * genv_blk[None, :, None, :])
                cte_blk = jnp.einsum("kijc,ic->kij", grad_T_blk, genv_blk)
            else:
                grad_A_blk = grad_T_blk
                cte_blk = cte_acc

            rhs_flat = grad_A_blk.reshape(n_det, n_sigma, n_sigma * C_d)
            B_flat = jax.vmap(
                lambda lu_k, piv_k, rhs_k: jax.scipy.linalg.lu_solve((lu_k, piv_k), rhs_k)
            )(lu_all, piv_all, rhs_flat)
            B_blk = B_flat.reshape(n_det, n_sigma, n_sigma, C_d)

            g_ld_blk = jnp.einsum("kiic->kc", B_blk)
            trb2_blk = jnp.einsum("kijc,kjic,c->k", B_blk, B_blk, vf)
            new_cte = (cte_acc + cte_blk) if has_atoms else cte_acc
            return (gsq_acc + gsq_blk, cmp_acc + cmp_blk, new_cte, trb2_acc + trb2_blk), g_ld_blk

        init_acc = (
            jnp.zeros((n_sigma, n_sigma), dtype=dt),
            jnp.zeros((n_det, n_sigma, n_sigma), dtype=cdt),
            jnp.zeros((n_det, n_sigma, n_sigma), dtype=cdt) if has_atoms else jnp.zeros((), dtype=dt),
            jnp.zeros((n_det,), dtype=cdt),
        )
        (grad_sq_theta, cross_MP_raw, cross_TE, tr_B2), g_ld_blocks = lax.scan(
            coord_scan_body, init_acc, (gh_blocks, coord_m_blocks, coord_a_blocks, valid_blocks)
        )
        grad_logdet = g_ld_blocks.transpose(1, 0, 2).reshape(n_det, n_pad)[:, :n_coords]
        lap_T = (phase[None, :, :] * (lap_M + M * (1j * lap_theta - grad_sq_theta)[None, :, :])
                 + _const(2.0, dt) * 1j * phase[None, :, :] * cross_MP_raw)
        if has_atoms:
            lap_A = lap_T * env_s[None, :, None] + T * lenv_s[None, :, None] + _const(2.0, dt) * cross_TE
        else:
            lap_A = lap_T
        A_inv_lap = jax.vmap(
            lambda lu_k, piv_k, rhs_k: jax.scipy.linalg.lu_solve((lu_k, piv_k), rhs_k)
        )(lu_all, piv_all, lap_A)
        tr_lap = jnp.einsum("kii->k", A_inv_lap)
        lap_logdet = tr_lap - tr_B2
        return log_det, grad_logdet, lap_logdet

    def det_scan_body(_, det_in):
        w_k, M_k, lap_M_k, T_k, lu_k, piv_k = det_in

        def coord_body_k(acc, blk_in):
            gsq_acc, cmp_acc, cte_acc, trb2_acc = acc
            gh_blk, cm_blk, ca_blk, valid_blk = blk_in
            gh_c, grad_theta_blk, gsq_blk, genv_blk, vf = _compute_coord_kinematics(
                gh_blk, cm_blk, ca_blk, valid_blk
            )
            grad_M_blk = jnp.einsum("icd,jd->ijc", gh_c, w_k)
            cmp_blk = jnp.einsum("ijc,ijc,c->ij", grad_M_blk, grad_theta_blk, vf)
            grad_T_blk = phase[:, :, None] * (
                grad_M_blk + 1j * M_k[:, :, None] * grad_theta_blk
            )
            if has_atoms:
                grad_A_blk = (grad_T_blk * env_s[:, None, None]
                              + T_k[:, :, None] * genv_blk[:, None, :])
                cte_blk = jnp.einsum("ijc,ic->ij", grad_T_blk, genv_blk)
            else:
                grad_A_blk = grad_T_blk
                cte_blk = cte_acc

            B_blk = jax.scipy.linalg.lu_solve(
                (lu_k, piv_k), grad_A_blk.reshape(n_sigma, n_sigma * C_d)
            ).reshape(n_sigma, n_sigma, C_d)
            g_ld_blk = jnp.einsum("iic->c", B_blk)
            trb2_blk = jnp.einsum("ijc,jic,c->", B_blk, B_blk, vf)
            new_cte = (cte_acc + cte_blk) if has_atoms else cte_acc
            return (gsq_acc + gsq_blk, cmp_acc + cmp_blk, new_cte, trb2_acc + trb2_blk), g_ld_blk

        init_k = (
            jnp.zeros((n_sigma, n_sigma), dtype=dt),
            jnp.zeros((n_sigma, n_sigma), dtype=cdt),
            jnp.zeros((n_sigma, n_sigma), dtype=cdt) if has_atoms else jnp.zeros((), dtype=dt),
            jnp.zeros((), dtype=cdt),
        )
        (gsq_k, cmp_k, cte_k, trb2_k), g_blocks_k = lax.scan(
            coord_body_k, init_k, (gh_blocks, coord_m_blocks, coord_a_blocks, valid_blocks)
        )
        grad_ld_k = g_blocks_k.reshape(n_pad)[:n_coords]
        lap_T_k = phase * (lap_M_k + M_k * (1j * lap_theta - gsq_k)) + _const(2.0, dt) * 1j * phase * cmp_k
        if has_atoms:
            lap_A_k = lap_T_k * env_s[:, None] + T_k * lenv_s[:, None] + _const(2.0, dt) * cte_k
        else:
            lap_A_k = lap_T_k
        A_inv_lap_k = jax.scipy.linalg.lu_solve((lu_k, piv_k), lap_A_k)
        lap_ld_k = jnp.trace(A_inv_lap_k) - trb2_k
        return None, (grad_ld_k, lap_ld_k)

    _, (grad_logdet, lap_logdet) = lax.scan(
        det_scan_body, None, (w_mat, M, lap_M, T, lu_all, piv_all)
    )
    return log_det, grad_logdet, lap_logdet


def analytical_ke(params, r, kvecs_up, kvecs_dn, L, n_up, atoms=None,
                  trunk_dtype=None, phys_dtype=None, coord_block_size=16,
                  scan_dets=False, charges=None):
    n_e = r.shape[0]
    n_dn = n_e - n_up
    pdt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    tdt = pdt if trunk_dtype is None else jnp.dtype(trunk_dtype)
    cdt = cplx_of(pdt)
    has_atoms = atoms is not None

    vh1, grad_h1, lap_h1 = _forward_laplacian_trunk(
        params, r, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt
    )
    v_env, grad_env, lap_env = _env_derivs(
        r, atoms, L, params["env_scale"], charges=charges, phys_dtype=pdt
    )
    ld_u, g_u, l_u = _spin_bloch_derivs(
        r, vh1, grad_h1, lap_h1, params["orb_up_re"], params["orb_up_im"],
        params["bf_shift"], kvecs_up, v_env, grad_env, lap_env,
        0, n_up, has_atoms, phys_dtype=pdt, coord_block_size=coord_block_size, scan_dets=scan_dets
    )
    ld_d, g_d, l_d = _spin_bloch_derivs(
        r, vh1, grad_h1, lap_h1, params["orb_dn_re"], params["orb_dn_im"],
        params["bf_shift"], kvecs_dn, v_env, grad_env, lap_env,
        n_up, n_dn, has_atoms, phys_dtype=pdt, coord_block_size=coord_block_size, scan_dets=scan_dets
    )

    log_det = ld_u + ld_d
    g_logdet = g_u + g_d
    lap_logdet = l_u + l_d
    det_w = (params["det_w_re"].astype(pdt) + 1j * params["det_w_im"].astype(pdt)).astype(cdt)
    max_re = jnp.max(jnp.real(log_det))
    w_exp = det_w * jnp.exp(log_det - max_re)
    p_k = w_exp / jnp.sum(w_exp)

    grad_slater = jnp.einsum("k,kd->d", p_k, g_logdet)
    lap_slater = jnp.sum(p_k * (lap_logdet + jnp.sum(g_logdet ** 2, axis=1)))
    beta_en = params["beta_en"] if has_atoms else _const(0.8, pdt)
    _, grad_j_3d, lap_j = _analytical_kato_jastrow(
        r, n_up, atoms, L, params["alpha_para"], params["alpha_anti"], beta_en,
        charges=charges, phys_dtype=pdt
    )
    grad_j = grad_j_3d.reshape(3 * n_e)
    return _const(-0.5, pdt) * (lap_slater + _const(2.0, pdt) * jnp.sum(grad_slater * grad_j)
                                + lap_j + jnp.sum(grad_j ** 2))


# =============================================================================
# 4. Clipping, MCMC, Streaming KFAC / Streaming SPRING / MinSR Optimizers
# =============================================================================

def ref_clip_and_center_el(el_all):
    """Radial 5*MAD complex clipping preserving residual phase direction + exact zero-mean."""
    dt = jnp.real(el_all).dtype
    eps = _eps_for_dtype(1e-12, dt)
    med = jnp.median(jnp.real(el_all)) + 1j * jnp.median(jnp.imag(el_all))
    dev = el_all - med
    rad = jnp.abs(dev)
    mad = jnp.median(rad) + eps
    scale = jnp.minimum(_const(1.0, dt), (_const(5.0, dt) * mad) / (rad + eps))
    el_clipped = med + dev * scale
    return el_clipped - jnp.mean(el_clipped)


def _flatten_batch_tree(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.concatenate([leaf.reshape(leaf.shape[0], -1) for leaf in leaves], axis=-1)


def _log_psi_re_im_grads_single(pp, rr, kv, L, n_up, atoms, trunk_dtype, phys_dtype, charges=None):
    """Single-forward exact real-tuple VJP returning (+grad Re log_psi, +grad Im log_psi)."""
    def f_re_im(q):
        lp = ref_log_psi_complex(
            q, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=trunk_dtype, phys_dtype=phys_dtype
        )
        return jnp.real(lp), jnp.imag(lp)

    _, vjp_fn = jax.vjp(f_re_im, pp)
    one = jnp.ones((), dtype=phys_dtype)
    zero = jnp.zeros((), dtype=phys_dtype)
    (g_re,) = vjp_fn((one, zero))
    (g_im,) = vjp_fn((zero, one))
    return g_re, g_im


def _kfac_dense_pairs(params):
    """Return ordered list of (weight_key, bias_key) dense trunk layers for KFAC."""
    n_layers = _infer_n_layers(params)
    pairs = [("w1_in", "b1_in"), ("w2_in", "b2_in")]
    for idx in range(n_layers):
        lnum = idx + 1
        pairs.append((f"w1_l{lnum}", f"b1_l{lnum}"))
        if idx < n_layers - 1:
            pairs.append((f"w2_l{lnum}", f"b2_l{lnum}"))
    return pairs


def _make_kfac_zero_hooks(params, n_e, n_up, trunk_dtype, phys_dtype):
    n_dn = n_e - n_up
    d1 = params["w1_in"].shape[-1]
    d2 = params["w2_in"].shape[-1]
    n_det = params["orb_up_re"].shape[0]
    n_layers = _infer_n_layers(params)
    hooks = {
        "w1_in": jnp.zeros((n_e, d1), dtype=trunk_dtype),
        "w2_in": jnp.zeros((n_e, n_e, d2), dtype=trunk_dtype),
        "orb_up_re": jnp.zeros((n_det, n_up, n_up), dtype=phys_dtype),
        "orb_up_im": jnp.zeros((n_det, n_up, n_up), dtype=phys_dtype),
        "orb_dn_re": jnp.zeros((n_det, n_dn, n_dn), dtype=phys_dtype),
        "orb_dn_im": jnp.zeros((n_det, n_dn, n_dn), dtype=phys_dtype),
    }
    for idx in range(n_layers):
        lnum = idx + 1
        hooks[f"w1_l{lnum}"] = jnp.zeros((n_e, d1), dtype=trunk_dtype)
        if idx < n_layers - 1:
            hooks[f"w2_l{lnum}"] = jnp.zeros((n_e, n_e, d2), dtype=trunk_dtype)
    return hooks


def _kfac_init_state(params, n_e, n_up, phys_dtype):
    """Initialize streaming KFAC EMA Kronecker factors, diagonal Fisher, and velocity.

    Resident memory is O(sum_l (d_in^2 + d_out^2) + P) — strictly O(1) in n_walkers!
    """
    n_dn = n_e - n_up
    d1 = params["w1_in"].shape[-1]
    n_det = params["orb_up_re"].shape[0]
    A_ema = {}
    G_ema = {}
    for wk, _ in _kfac_dense_pairs(params):
        din, dout = params[wk].shape
        A_ema[wk] = jnp.eye(din + 1, dtype=phys_dtype)
        G_ema[wk] = jnp.eye(dout, dtype=phys_dtype)
    # Complex Bloch orbital head Kronecker factors: A is (d1, d1), G is (n_det, n_sigma, n_sigma)
    for ok, n_sig in (("orb_up_re", n_up), ("orb_up_im", n_up),
                      ("orb_dn_re", n_dn), ("orb_dn_im", n_dn)):
        A_ema[ok] = jnp.eye(d1, dtype=phys_dtype)
        G_ema[ok] = jnp.broadcast_to(jnp.eye(n_sig, dtype=phys_dtype)[None, :, :], (n_det, n_sig, n_sig)).copy()

    F_diag = jax.tree_util.tree_map(lambda x: jnp.ones_like(x, dtype=phys_dtype), params)
    vel = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {
        "vel": vel,
        "A": A_ema,
        "G": G_ema,
        "F_diag": F_diag,
        "step": jnp.zeros((), dtype=jnp.int32),
    }


def _kfac_single_walker_stats(pp, rr, kv, de, L, n_e, n_up, atoms, charges,
                              trunk_dtype, phys_dtype):
    """Single-forward real-tuple VJP extracting exact variational grad + Kronecker stats."""
    z_zeros = _make_kfac_zero_hooks(pp, n_e, n_up, trunk_dtype, phys_dtype)

    def f_re_im_acts(q, zh):
        lp, acts = ref_log_psi_complex(
            q, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=trunk_dtype, phys_dtype=phys_dtype,
            z_hooks=zh, return_acts=True,
        )
        return (jnp.real(lp), jnp.imag(lp)), acts

    _, vjp_fn, acts = jax.vjp(f_re_im_acts, pp, z_zeros, has_aux=True)
    one = jnp.ones((), dtype=phys_dtype)
    zero = jnp.zeros((), dtype=phys_dtype)
    g_p_re, g_z_re = vjp_fn((one, zero))
    g_p_im, g_z_im = vjp_fn((zero, one))

    # Exact unbiased variational gradient contribution for this walker
    w_re = _const(2.0, phys_dtype) * jnp.real(de).astype(phys_dtype)
    w_im = _const(2.0, phys_dtype) * jnp.imag(de).astype(phys_dtype)
    g_var = jax.tree_util.tree_map(
        lambda gr, gi: w_re * gr.astype(phys_dtype) + w_im * gi.astype(phys_dtype),
        g_p_re, g_p_im,
    )
    # Exact uncentered squared score for diagonal Fisher on non-KFAC leaves
    f_sq = jax.tree_util.tree_map(
        lambda gr, gi: gr.astype(phys_dtype) ** 2 + gi.astype(phys_dtype) ** 2,
        g_p_re, g_p_im,
    )
    g_re_p = jax.tree_util.tree_map(lambda x: x.astype(phys_dtype), g_p_re)
    g_im_p = jax.tree_util.tree_map(lambda x: x.astype(phys_dtype), g_p_im)

    A_w = {}
    G_w = {}
    gz_re_w = {}
    gz_im_w = {}
    for wk, _ in _kfac_dense_pairs(pp):
        x = acts[wk].astype(phys_dtype)
        x_flat = x.reshape(-1, x.shape[-1])
        n_loc = x_flat.shape[0]
        ones_col = jnp.ones((n_loc, 1), dtype=phys_dtype)
        x_aug = jnp.concatenate([x_flat, ones_col], axis=-1)            # (n_loc, d_in + 1)
        A_w[wk] = (x_aug.T @ x_aug) / _const(float(n_loc), phys_dtype)

        gr = g_z_re[wk].astype(phys_dtype).reshape(n_loc, -1)
        gi = g_z_im[wk].astype(phys_dtype).reshape(n_loc, -1)
        # Scale G by n_loc (sum over locations) so Tr(A (x) G) matches exact Fisher scale
        G_w[wk] = (gr.T @ gr) + (gi.T @ gi)
        gz_re_w[wk] = jnp.mean(gr, axis=0)                              # (d_out,)
        gz_im_w[wk] = jnp.mean(gi, axis=0)                              # (d_out,)

    for ok in ("orb_up_re", "orb_up_im", "orb_dn_re", "orb_dn_im"):
        h_s = acts[ok].astype(phys_dtype)                               # (n_sig, d1)
        n_sig = h_s.shape[0]
        A_w[ok] = (h_s.T @ h_s) / _const(float(n_sig), phys_dtype)
        # g_z has shape (n_det, n_sig_elec, n_sig_orb)
        gr = g_z_re[ok].astype(phys_dtype)
        gi = g_z_im[ok].astype(phys_dtype)
        G_w[ok] = jnp.einsum("kij,kil->kjl", gr, gr) + jnp.einsum("kij,kil->kjl", gi, gi)
        gz_re_w[ok] = jnp.mean(gr, axis=1)                              # (n_det, n_sig_orb)
        gz_im_w[ok] = jnp.mean(gi, axis=1)                              # (n_det, n_sig_orb)

    return g_var, g_re_p, g_im_p, f_sq, A_w, G_w, gz_re_w, gz_im_w


def _kfac_solve_update(params, grad_mean, A_cur, G_cur, F_diag_cur, kfac_state,
                       damping=1e-3, cov_ema_decay=0.95, norm_constraint=1e-3,
                       phys_dtype=F64):
    """Apply EMA smoothing, factored Tikhonov damping, Cholesky KFAC solve, and KL trust region."""
    step = kfac_state["step"]
    # On step 0, initialize EMA directly from the first empirical estimate (no bias toward I)
    decay = jnp.where(step == 0, _const(0.0, phys_dtype), _const(cov_ema_decay, phys_dtype))
    one_m = _const(1.0, phys_dtype) - decay

    A_new = jax.tree_util.tree_map(lambda a0, a1: decay * a0 + one_m * a1, kfac_state["A"], A_cur)
    G_new = jax.tree_util.tree_map(lambda g0, g1: decay * g0 + one_m * g1, kfac_state["G"], G_cur)
    F_new = jax.tree_util.tree_map(lambda f0, f1: decay * f0 + one_m * f1, kfac_state["F_diag"], F_diag_cur)

    lam = _const(damping, phys_dtype)
    eps = _const(1e-12, phys_dtype)
    dp = {}
    handled = set()

    for wk, bk in _kfac_dense_pairs(params):
        A = A_new[wk]
        G = G_new[wk]
        dA, dG = A.shape[0], G.shape[0]
        trA = jnp.trace(A) / _const(float(dA), phys_dtype)
        trG = jnp.trace(G) / _const(float(dG), phys_dtype)
        pi = jnp.sqrt(jnp.maximum(trA, eps) / jnp.maximum(trG, eps))
        pi = jnp.clip(pi, _const(1e-2, phys_dtype), _const(1e2, phys_dtype))
        sqrt_lam = jnp.sqrt(lam)
        A_reg = A + (sqrt_lam * pi) * jnp.eye(dA, dtype=phys_dtype)
        G_reg = G + (sqrt_lam / pi) * jnp.eye(dG, dtype=phys_dtype)

        gw = grad_mean[wk].astype(phys_dtype)
        gb = grad_mean[bk].astype(phys_dtype)[None, :]
        g_aug = jnp.concatenate([gw, gb], axis=0)                       # (d_in + 1, d_out)
        tmp = jax.scipy.linalg.solve(A_reg, g_aug, assume_a="pos")
        upd_aug = jax.scipy.linalg.solve(G_reg, tmp.T, assume_a="pos").T
        dp[wk] = upd_aug[:-1, :]
        dp[bk] = upd_aug[-1, :]
        handled.add(wk)
        handled.add(bk)

    for ok in ("orb_up_re", "orb_up_im", "orb_dn_re", "orb_dn_im"):
        A = A_new[ok]                                                   # (d1, d1)
        G_all = G_new[ok]                                               # (n_det, n_sig, n_sig)
        dA = A.shape[0]
        dG = G_all.shape[1]
        trA = jnp.trace(A) / _const(float(dA), phys_dtype)
        eyeA = jnp.eye(dA, dtype=phys_dtype)
        eyeG = jnp.eye(dG, dtype=phys_dtype)
        sqrt_lam = jnp.sqrt(lam)

        def solve_det(G_k, grad_k):
            # grad_k: (n_sig, d1) => upd_k = G_reg^{-1} @ grad_k @ A_reg^{-1}
            trG = jnp.trace(G_k) / _const(float(dG), phys_dtype)
            pi = jnp.clip(jnp.sqrt(jnp.maximum(trA, eps) / jnp.maximum(trG, eps)),
                          _const(1e-2, phys_dtype), _const(1e2, phys_dtype))
            A_reg = A + (sqrt_lam * pi) * eyeA
            G_reg = G_k + (sqrt_lam / pi) * eyeG
            tmp = jax.scipy.linalg.solve(G_reg, grad_k, assume_a="pos")
            return jax.scipy.linalg.solve(A_reg, tmp.T, assume_a="pos").T

        dp[ok] = jax.vmap(solve_det)(G_all, grad_mean[ok].astype(phys_dtype))
        handled.add(ok)

    # Exact centered diagonal Fisher for remaining small scalars / vectors
    for k in params.keys():
        if k not in handled:
            dp[k] = grad_mean[k].astype(phys_dtype) / (jnp.maximum(F_new[k], _const(0.0, phys_dtype)) + lam)

    # KL trust-region norm constraint (Martens & Grosse / FermiNet / DeepSolid)
    sq_norm = sum(
        jnp.sum(grad_mean[k].astype(phys_dtype) * dp[k])
        for k in params.keys()
    )
    sq_norm = jnp.maximum(sq_norm, _const(0.0, phys_dtype))
    tr_scale = jnp.minimum(
        _const(1.0, phys_dtype),
        jnp.sqrt(_const(norm_constraint, phys_dtype) / (sq_norm + eps)),
    )
    dp = jax.tree_util.tree_map(lambda d: (d * tr_scale).astype(phys_dtype), dp)
    new_state = {
        "vel": kfac_state["vel"],
        "A": A_new,
        "G": G_new,
        "F_diag": F_new,
        "step": step + jnp.int32(1),
    }
    return dp, new_state


def init_walkers(key, n_twists, n_walkers, n_e, L, atoms, charges=None, dtype=REAL):
    """Initialize periodic walkers; supports arbitrary 3x3 L and heteronuclear Z_I allocation."""
    L_mat, _, L_inv_T, _, _ = _lattice_tensors(L, dtype)
    w_list = []
    if atoms is not None:
        atoms_d = jnp.asarray(atoms, dtype=dtype)
        n_a = atoms_d.shape[0]
        if charges is None and n_a == n_e:
            # Exact legacy H-chain initialization
            centers = atoms_d
            sigmas = jnp.full((n_e, 1), 0.35, dtype=dtype)
        else:
            z_np = np.ones((n_a,), dtype=np.float64) if charges is None else np.asarray(charges, dtype=np.float64)
            counts = np.maximum(0, np.round(z_np).astype(int))
            diff = int(n_e - np.sum(counts))
            if diff != 0:
                order = np.argsort(-z_np)
                for idx in range(abs(diff)):
                    a_idx = int(order[idx % n_a])
                    counts[a_idx] = max(0, counts[a_idx] + (1 if diff > 0 else -1))
            # Distribute spin-up and spin-down electrons evenly across every atom
            up_idx, dn_idx = [], []
            for a_idx, cnt in enumerate(counts):
                for c in range(int(cnt)):
                    if len(up_idx) <= len(dn_idx):
                        up_idx.append(a_idx)
                    else:
                        dn_idx.append(a_idx)
            assign = np.array((up_idx + dn_idx)[:n_e], dtype=np.int32)
            centers = atoms_d[assign]
            z_assign = jnp.asarray(z_np[assign], dtype=dtype)
            sigmas = (_const(0.35, dtype) / jnp.sqrt(jnp.maximum(z_assign, _const(1.0, dtype))))[:, None]
    else:
        centers = None
        sigmas = None

    for _ in range(n_twists):
        key, kw = jax.random.split(key)
        if atoms is None:
            s_rand = jax.random.uniform(kw, (n_walkers, n_e, 3), dtype=dtype)
            rw = s_rand @ L_mat.T
        else:
            raw = (jnp.broadcast_to(centers[None, :, :], (n_walkers, n_e, 3))
                   + sigmas[None, :, :] * jax.random.normal(kw, (n_walkers, n_e, 3), dtype=dtype))
            rw = wrap_positions(raw, L_mat)
        w_list.append(rw)
    return jnp.stack(w_list, axis=0), key


def make_mcmc_fn(log_psi_single_twist, L, n_walkers, mcmc_steps, dtype=REAL, micro_batch=None):
    """Micro-batched Metropolis-Hastings MCMC kernel supporting arbitrary 3x3 lattice L."""
    dt = jnp.dtype(dtype)
    L_mat, _, _, _, _ = _lattice_tensors(L, dt)
    m = n_walkers if (micro_batch is None or int(micro_batch) >= n_walkers) else int(micro_batch)
    if n_walkers % m != 0:
        for cand in range(m, 0, -1):
            if n_walkers % cand == 0:
                m = cand
                break
    n_mc_chunks = n_walkers // m

    def mcmc_twist(p, r_w, kv, ss, k_tw):
        def log_prob(rr):
            return _const(2.0, dt) * jnp.real(log_psi_single_twist(p, rr, kv)).astype(dt)

        def eval_lp_batch(r_batch):
            if n_mc_chunks == 1:
                return jax.vmap(log_prob)(r_batch)
            rc = r_batch.reshape(n_mc_chunks, m, r_batch.shape[1], 3)
            _, lpc = lax.scan(lambda _, rb: (None, jax.vmap(log_prob)(rb)), None, rc)
            return lpc.reshape(n_walkers)

        def one_mcmc(c, _):
            r_c, lp_c, k_c = c
            k_c, k1, k2 = jax.random.split(k_c, 3)
            prop = wrap_positions(r_c + ss * jax.random.normal(k1, r_c.shape, dtype=dt), L_mat)
            lp_p = eval_lp_batch(prop)
            acc = jnp.log(jax.random.uniform(k2, (n_walkers,), dtype=dt)) < (lp_p - lp_c)
            return (jnp.where(acc[:, None, None], prop, r_c), jnp.where(acc, lp_p, lp_c), k_c), jnp.mean(acc)

        lp0 = eval_lp_batch(r_w)
        (r_out, _, _), accs = lax.scan(one_mcmc, (r_w, lp0, k_tw), None, length=mcmc_steps)
        mean_acc = jnp.mean(accs)
        ss_next = jnp.where(mean_acc > 0.55, ss * 1.02, jnp.where(mean_acc < 0.45, ss * 0.98, ss))
        return r_out, ss_next, mean_acc

    return mcmc_twist


# =============================================================================
# 5. System Builders: 3D HEG, 1D H-Chain, General Crystal & Rock-Salt LiH
# =============================================================================

def make_heg_spec(n_e, n_walkers, n_twists=1, seed=101, dtype="float64",
                  d1=24, d2=12, n_det=4, mcmc_steps=6, twists=None, r_s=2.0,
                  n_real=2, n_rec=3, n_layers=2, spin_split=False):
    if n_e % 2 != 0:
        raise ValueError("n_e must be even for a closed-shell HEG")
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    n_up = n_e // 2
    L_val = ((4.0 * math.pi * n_e / 3.0) ** (1.0 / 3.0)) * r_s
    L_d = np.array([L_val, L_val, L_val], dtype=np.float64)
    if twists is None:
        twists = np.array([[0.13, 0.21, 0.07]], dtype=np.float64)
    twists = np.asarray(twists, dtype=np.float64)
    ew = build_ewald_params(L_d, n_real=n_real, n_rec=n_rec, dtype=phys_dt, atoms=None)
    kvecs_list = [get_closed_shell_kvecs(n_up, L_d, twist_frac=tw, dtype=phys_dt) for tw in twists]
    params = init_ref_params(
        jax.random.PRNGKey(seed), n_e, n_up, d1=d1, d2=d2, n_det=n_det,
        has_atoms=False, dtype=phys_dt, n_layers=n_layers, spin_split=spin_split,
    )
    walkers, _ = init_walkers(
        jax.random.PRNGKey(seed + 9000), len(twists), n_walkers, n_e,
        ew["L"], None, dtype=phys_dt,
    )
    return {
        "name": f"HEG-{n_e}e", "n_e": n_e, "n_up": n_up, "n_det": n_det,
        "n_layers": n_layers, "d1": d1, "d2": d2, "spin_split": bool(spin_split),
        "n_walkers": n_walkers, "n_twists": len(twists), "mcmc_steps": mcmc_steps,
        "L_diag": L_d, "L_mat": np.diag(L_d), "r_s": r_s,
        "atoms": None, "charges": None, "ewald": ew,
        "kvecs_list": kvecs_list, "kvecs_arr": jnp.stack(kvecs_list, axis=0),
        "params": params, "walkers": walkers, "seed": seed,
        "mode": mode_name,
        "dtype": str(jnp.dtype(phys_dt).name),
        "trunk_dtype": str(jnp.dtype(trunk_dt).name),
        "phys_dtype": str(jnp.dtype(phys_dt).name),
    }


def make_hchain_spec(n_e, n_walkers, n_twists=1, seed=112, dtype="float64",
                     d1=24, d2=12, n_det=4, mcmc_steps=6, twists=None, spacing=1.8,
                     L_perp=12.0, n_real=2, n_rec=3, n_layers=2, spin_split=False):
    if n_e % 2 != 0:
        raise ValueError("n_e must be even for closed-shell H-chain")
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    n_up = n_e // 2
    L_d = np.array([n_e * spacing, L_perp, L_perp], dtype=np.float64)
    atoms = jnp.array([[i * spacing, 0.0, 0.0] for i in range(n_e)], dtype=phys_dt)
    if twists is None:
        twists = np.array([[0.17, 0.0, 0.0]], dtype=np.float64)
    twists = np.asarray(twists, dtype=np.float64)
    ew = build_ewald_params(L_d, n_real=n_real, n_rec=n_rec, dtype=phys_dt, atoms=atoms, charges=None)
    kvecs_list = [get_closed_shell_kvecs(n_up, L_d, twist_frac=tw, dtype=phys_dt) for tw in twists]
    params = init_ref_params(
        jax.random.PRNGKey(seed), n_e, n_up, d1=d1, d2=d2, n_det=n_det,
        has_atoms=True, dtype=phys_dt, n_layers=n_layers, spin_split=spin_split,
        has_z_feature=False,
    )
    walkers, _ = init_walkers(
        jax.random.PRNGKey(seed + 9000), len(twists), n_walkers, n_e,
        ew["L"], atoms, charges=None, dtype=phys_dt,
    )
    return {
        "name": f"H-chain-{n_e}e", "n_e": n_e, "n_up": n_up, "n_det": n_det,
        "n_layers": n_layers, "d1": d1, "d2": d2, "spin_split": bool(spin_split),
        "n_walkers": n_walkers, "n_twists": len(twists), "mcmc_steps": mcmc_steps,
        "L_diag": L_d, "L_mat": np.diag(L_d), "spacing": spacing,
        "atoms": atoms, "charges": None, "ewald": ew,
        "kvecs_list": kvecs_list, "kvecs_arr": jnp.stack(kvecs_list, axis=0),
        "params": params, "walkers": walkers, "seed": seed,
        "mode": mode_name,
        "dtype": str(jnp.dtype(phys_dt).name),
        "trunk_dtype": str(jnp.dtype(trunk_dt).name),
        "phys_dtype": str(jnp.dtype(phys_dt).name),
    }


def make_crystal_spec(name, lattice, atoms, charges, n_walkers, n_up=None,
                      seed=201, dtype="mixed_fp32", d1=256, d2=32, n_det=16,
                      n_layers=4, spin_split=True, has_z_feature=True,
                      mcmc_steps=10, twists=None, n_real=None, n_rec=None):
    """Build a general periodic crystal spec with arbitrary 3x3 lattice and heteronuclear Z_I."""
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    L_mat = as_lattice_matrix_np(lattice)
    atoms_np = np.asarray(atoms, dtype=np.float64)
    charges_np = np.asarray(charges, dtype=np.float64)
    if atoms_np.ndim != 2 or atoms_np.shape[1] != 3:
        raise ValueError(f"atoms must have shape (N_ion, 3), got {atoms_np.shape}")
    if charges_np.shape != (atoms_np.shape[0],):
        raise ValueError(f"charges shape {charges_np.shape} != ({atoms_np.shape[0]},)")

    n_e = int(round(float(np.sum(charges_np))))
    if n_up is None:
        if n_e % 2 != 0:
            raise ValueError(f"Odd total electron count {n_e}; please specify n_up explicitly")
        n_up = n_e // 2

    if twists is None:
        twists = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    twists = np.asarray(twists, dtype=np.float64)

    atoms_j = jnp.array(atoms_np, dtype=phys_dt)
    charges_j = jnp.array(charges_np, dtype=phys_dt)
    ew = build_ewald_params(
        L_mat, n_real=n_real, n_rec=n_rec, dtype=phys_dt,
        atoms=atoms_np, charges=charges_np,
    )
    kvecs_list = [get_closed_shell_kvecs(n_up, L_mat, twist_frac=tw, dtype=phys_dt) for tw in twists]
    kvecs_dn_list = [get_closed_shell_kvecs(n_e - n_up, L_mat, twist_frac=tw, dtype=phys_dt) for tw in twists]
    if n_up != n_e - n_up:
        raise ValueError("Currently spin-unpolarized (n_up == n_dn) is required for shared kvecs_arr")

    params = init_ref_params(
        jax.random.PRNGKey(seed), n_e, n_up, d1=d1, d2=d2, n_det=n_det,
        has_atoms=True, dtype=phys_dt, n_layers=n_layers,
        spin_split=spin_split, has_z_feature=has_z_feature,
    )
    walkers, _ = init_walkers(
        jax.random.PRNGKey(seed + 9000), len(twists), n_walkers, n_e,
        ew["L_mat"], atoms_j, charges=charges_j, dtype=phys_dt,
    )
    return {
        "name": name, "n_e": n_e, "n_up": n_up, "n_det": n_det,
        "n_layers": n_layers, "d1": d1, "d2": d2, "spin_split": bool(spin_split),
        "n_walkers": n_walkers, "n_twists": len(twists), "mcmc_steps": mcmc_steps,
        "L_mat": L_mat, "L_diag": np.diag(L_mat) if np.allclose(L_mat, np.diag(np.diag(L_mat))) else None,
        "atoms": atoms_j, "charges": charges_j, "ewald": ew,
        "kvecs_list": kvecs_list, "kvecs_arr": jnp.stack(kvecs_list, axis=0),
        "params": params, "walkers": walkers, "seed": seed,
        "mode": mode_name,
        "dtype": str(jnp.dtype(phys_dt).name),
        "trunk_dtype": str(jnp.dtype(trunk_dt).name),
        "phys_dtype": str(jnp.dtype(phys_dt).name),
    }


def make_lih_spec(supercell=(2, 2, 2), a_bohr=7.674, cell_type="primitive",
                  n_walkers=64, seed=301, dtype="mixed_fp32",
                  d1=256, d2=32, n_det=16, n_layers=4, spin_split=True,
                  mcmc_steps=10, twists=None, n_real=None, n_rec=None):
    """Build Rock-Salt (B1) LiH crystal supercell (Z_Li=3, Z_H=1; 4 electrons/formula unit).

    Parameters
    ----------
    supercell : tuple[int, int, int]
        Supercell replication along lattice vectors.
        - ``cell_type="primitive"`` (non-orthogonal fcc rhombohedral):
          (1,1,1) -> 4e, (2,2,2) -> 32e, (3,3,3) -> 108e.
        - ``cell_type="conventional"`` (cubic):
          (1,1,1) -> 16e, (2,2,2) -> 128e.
    a_bohr : float
        Conventional cubic lattice parameter in Bohr (experimental ~ 7.674 Bohr = 4.061 A).
    """
    sx, sy, sz = (int(supercell[0]), int(supercell[1]), int(supercell[2]))
    a = float(a_bohr)
    if cell_type == "primitive":
        # Non-orthogonal fcc primitive vectors as columns of L_prim
        L_prim = 0.5 * a * np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ], dtype=np.float64)
        basis_frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
        basis_z = np.array([3.0, 1.0], dtype=np.float64)
    elif cell_type == "conventional":
        L_prim = a * np.eye(3, dtype=np.float64)
        basis_frac = np.array([
            [0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5],
        ], dtype=np.float64)
        basis_z = np.array([3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    else:
        raise ValueError(f"cell_type must be 'primitive' or 'conventional', got {cell_type!r}")

    L_super = L_prim @ np.diag([sx, sy, sz])
    atoms_list = []
    z_list = []
    for ix in range(sx):
        for iy in range(sy):
            for iz in range(sz):
                shift = np.array([ix, iy, iz], dtype=np.float64)
                for bf, zv in zip(basis_frac, basis_z):
                    r_cart = (bf + shift) @ L_prim.T
                    atoms_list.append(r_cart)
                    z_list.append(zv)
    atoms_np = np.asarray(atoms_list, dtype=np.float64)
    charges_np = np.asarray(z_list, dtype=np.float64)
    n_e = int(round(float(np.sum(charges_np))))
    tag = "prim" if cell_type == "primitive" else "conv"
    name = f"LiH-{tag}-{sx}x{sy}x{sz}-{n_e}e"
    spec = make_crystal_spec(
        name=name, lattice=L_super, atoms=atoms_np, charges=charges_np,
        n_walkers=n_walkers, seed=seed, dtype=dtype,
        d1=d1, d2=d2, n_det=n_det, n_layers=n_layers, spin_split=spin_split,
        has_z_feature=True, mcmc_steps=mcmc_steps, twists=twists,
        n_real=n_real, n_rec=n_rec,
    )
    spec["a_bohr"] = a
    spec["cell_type"] = cell_type
    spec["supercell"] = (sx, sy, sz)
    spec["n_formula_units"] = n_e // 4
    return spec


def _spec_dtypes(spec):
    tdt = jnp.dtype(spec.get("trunk_dtype", spec.get("dtype", "float64")))
    pdt = jnp.dtype(spec.get("phys_dtype", spec.get("dtype", "float64")))
    return tdt, pdt


def _spec_lattice(spec):
    ew = spec["ewald"]
    return ew["L_mat"] if "L_mat" in ew else ew["L"]


# =============================================================================
# 6. Core Execution Factories: Energy, Stage-A Operator, VMC Step & Multi-GPU
# =============================================================================

def make_energy_fn(spec, coord_block_size=16, scan_dets=False):
    """Batched (local energy, log psi, (grad_re, grad_im)) for equivalence & precision gates."""
    n_up = int(spec["n_up"])
    L = _spec_lattice(spec)
    atoms, charges, ew = spec["atoms"], spec.get("charges"), spec["ewald"]
    tdt, pdt = _spec_dtypes(spec)

    def el_one(pp, rr, kv):
        pe = _potential_energy(rr, atoms, ew, charges=charges)
        ke = analytical_ke(
            pp, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
            coord_block_size=coord_block_size, scan_dets=scan_dets,
        )
        return ke + pe

    def grad_re_im_one(pp, rr, kv):
        return _log_psi_re_im_grads_single(pp, rr, kv, L, n_up, atoms, tdt, pdt, charges=charges)

    el_batch = jax.jit(jax.vmap(el_one, in_axes=(None, 0, 0)))
    lp_batch = jax.jit(jax.vmap(
        lambda pp, rr, kv: ref_log_psi_complex(
            pp, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        in_axes=(None, 0, 0)))
    grad_re_im_batch = jax.jit(jax.vmap(grad_re_im_one, in_axes=(None, 0, 0)))
    return el_batch, lp_batch, grad_re_im_batch


def make_operator_step(spec, micro_batch, coord_block_size=16, scan_dets=False):
    """Stage-A Dual-Pass micro-batched operator (Pass 1 E_L -> Pass 2 surrogate gradient)."""
    n_up = int(spec["n_up"])
    L = _spec_lattice(spec)
    atoms, charges, ew = spec["atoms"], spec.get("charges"), spec["ewald"]
    tdt, pdt = _spec_dtypes(spec)
    m = int(micro_batch)

    @jax.jit
    def operator_step(params, r_batch, kv_batch):
        n_w = r_batch.shape[0]
        mb = min(m, n_w)
        if n_w % mb != 0:
            raise ValueError(f"micro_batch={mb} must divide n_walkers={n_w}")
        n_chunks = n_w // mb
        r_chunks = r_batch.reshape(n_chunks, mb, r_batch.shape[1], 3)
        k_chunks = kv_batch.reshape(n_chunks, mb, kv_batch.shape[1], 3)

        def el_one(rr, kv):
            pe = _potential_energy(rr, atoms, ew, charges=charges)
            ke = analytical_ke(
                params, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
                trunk_dtype=tdt, phys_dtype=pdt,
                coord_block_size=coord_block_size, scan_dets=scan_dets,
            )
            return ke + pe

        _, el_chunks = lax.scan(lambda _, inp: (None, jax.vmap(el_one)(inp[0], inp[1])), None, (r_chunks, k_chunks))
        el_all = lax.stop_gradient(el_chunks.reshape(-1))
        d_el = ref_clip_and_center_el(el_all)
        d_chunks = d_el.reshape(n_chunks, mb)

        def pass2_loss_mb(p, r_mb, k_mb, d_mb):
            def surr(rr, kv, de):
                lp = ref_log_psi_complex(
                    p, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
                    trunk_dtype=tdt, phys_dtype=pdt,
                )
                return _const(2.0, pdt) * (jnp.real(de) * jnp.real(lp) + jnp.imag(de) * jnp.imag(lp))
            return jnp.sum(jax.vmap(surr)(r_mb, k_mb, d_mb))

        grad_mb_fn = jax.grad(pass2_loss_mb)

        def pass2_body(g_acc, chunk_in):
            r_mb, k_mb, d_mb = chunk_in
            g_mb = grad_mb_fn(params, r_mb, k_mb, d_mb)
            return jax.tree_util.tree_map(lambda a, b: a + b, g_acc, g_mb), None

        init_g = jax.tree_util.tree_map(jnp.zeros_like, params)
        g_sum, _ = lax.scan(pass2_body, init_g, (r_chunks, k_chunks, d_chunks))
        grad_mean = jax.tree_util.tree_map(lambda g: g / _const(n_w, pdt), g_sum)
        return el_all, grad_mean

    return operator_step


def make_vmc_step(spec, micro_batch, coord_block_size=16, scan_dets=False,
                  momentum_beta=0.85, optimizer="minsr",
                  kfac_damping=1e-3, kfac_ema_decay=0.95, kfac_norm_constraint=1e-3,
                  kfac_centered=False,
                  spring_damping=1e-3, spring_mu=0.90,
                  spring_shuffle=False, spring_relax=1.0,
                  minsr_jac_dtype=None, minsr_damping_mode="lm", minsr_iso_damping=1e-3,
                  cg_damping=1e-3, cg_iters=20, cg_tol=1e-6, cg_mu=0.0):
    """Jitted full VMC step supporting ``minsr``, ``streaming_kfac``, ``streaming_spring``, and ``streaming_cgsr``.

    - ``minsr``            : Exact full sample-space realified complex MinSR (supports float64/float32 Jacobian & LM/isotropic damping).
    - ``streaming_kfac``   : Dual-pass micro-batched realified Fubini-Study KFAC
                             (O(1) optimizer VRAM in n_walkers; optional centered G factors).
    - ``streaming_spring`` : Block-Kaczmarz streaming SPRING (O(m * P) block Jacobian
                             memory with exact Pass-2A global mean centering; optional shuffle & relaxation).
    - ``streaming_cgsr``   : Matrix-free micro-batched JVP/VJP Conjugate-Gradient SR
                             (O(P) optimizer state, O(m * acts) workspace, micro-batch-invariant exact SR).
    """
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}")

    n_e, n_up = int(spec["n_e"]), int(spec["n_up"])
    n_dn = n_e - n_up
    L = _spec_lattice(spec)
    atoms, charges, ew = spec["atoms"], spec.get("charges"), spec["ewald"]
    kvecs_arr = spec["kvecs_arr"]
    n_twists, n_walkers = int(spec["n_twists"]), int(spec["n_walkers"])
    tdt, pdt = _spec_dtypes(spec)

    if minsr_jac_dtype is None:
        jdt = pdt
    elif isinstance(minsr_jac_dtype, str):
        jdt = F32 if minsr_jac_dtype.strip().lower() in ("float32", "fp32", "f32") else F64
    else:
        jdt = jnp.dtype(minsr_jac_dtype)

    mcmc_twist = make_mcmc_fn(
        lambda p, rr, kv: ref_log_psi_complex(
            p, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        L, n_walkers, int(spec["mcmc_steps"]), dtype=pdt, micro_batch=micro_batch,
    )

    n_w = n_twists * n_walkers
    m = int(micro_batch)
    if n_w % m != 0:
        raise ValueError(f"micro_batch={m} must divide n_twists*n_walkers={n_w}")
    n_chunks = n_w // m

    # Location counts for centered Kronecker G factor parallel-axis correction
    kfac_n_loc = {}
    for wk, _ in _kfac_dense_pairs(spec["params"]):
        if wk.startswith("w2"):
            kfac_n_loc[wk] = float(n_e * n_e)
        else:
            kfac_n_loc[wk] = float(n_e)
    for ok in ("orb_up_re", "orb_up_im"):
        kfac_n_loc[ok] = float(n_up)
    for ok in ("orb_dn_re", "orb_dn_im"):
        kfac_n_loc[ok] = float(n_dn)

    def _el_chunk(pp, rc, kc):
        def el_one(rr, kv):
            pe = _potential_energy(rr, atoms, ew, charges=charges)
            ke = analytical_ke(
                pp, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
                trunk_dtype=tdt, phys_dtype=pdt,
                coord_block_size=coord_block_size, scan_dets=scan_dets,
            )
            return ke + pe
        return jax.vmap(el_one)(rc, kc)

    def step_body(carry, lr_val):
        p, opt_state, w_all, ss_all, rng_k = carry
        lr_p = jnp.asarray(lr_val, dtype=pdt)
        rng_k, k_mc, k_shuf = jax.random.split(rng_k, 3)
        w_all, ss_all, _ = jax.vmap(lambda rw, kv, ss, kk: mcmc_twist(p, rw, kv, ss, kk))(
            w_all, kvecs_arr, ss_all, jax.random.split(k_mc, n_twists)
        )

        r_flat = w_all.reshape(n_w, n_e, 3)
        k_flat = jnp.repeat(kvecs_arr, n_walkers, axis=0)
        r_chunks = r_flat.reshape(n_chunks, m, n_e, 3)
        k_chunks = k_flat.reshape(n_chunks, m, kvecs_arr.shape[1], 3)

        # --- Pass 1: local energies, micro-batched ---
        _, el_chunks = lax.scan(lambda _, inp: (None, _el_chunk(p, inp[0], inp[1])), None, (r_chunks, k_chunks))
        el_all = lax.stop_gradient(el_chunks.reshape(-1))
        d_tw = jax.vmap(ref_clip_and_center_el)(el_all.reshape(n_twists, n_walkers))
        d_flat = d_tw.reshape(-1)
        inv_nw = _const(1.0 / n_w, pdt)

        if optimizer == "minsr":
            def grad_chunk(pp, rc, kc):
                g_re, g_im = jax.vmap(
                    lambda rr, kv: _log_psi_re_im_grads_single(pp, rr, kv, L, n_up, atoms, tdt, pdt, charges=charges)
                )(rc, kc)
                return _flatten_batch_tree(g_re).astype(jdt), _flatten_batch_tree(g_im).astype(jdt)

            _, (g_re_c, g_im_c) = lax.scan(
                lambda _, inp: (None, grad_chunk(p, inp[0], inp[1])), None, (r_chunks, k_chunks)
            )
            O_re = g_re_c.reshape(n_twists, n_walkers, -1)
            O_im = g_im_c.reshape(n_twists, n_walkers, -1)
            U_re = (O_re - jnp.mean(O_re, axis=1, keepdims=True)).reshape(n_w, -1)
            U_im = (O_im - jnp.mean(O_im, axis=1, keepdims=True)).reshape(n_w, -1)
            O = jnp.concatenate([U_re, U_im], axis=0)                   # (2*N_w, P) in jdt
            rhs = jnp.concatenate([_const(2.0, pdt) * jnp.real(d_flat),
                                   _const(2.0, pdt) * jnp.imag(d_flat)], axis=0)

            T_mat = inv_nw * (O @ O.T).astype(pdt)
            if minsr_damping_mode == "isotropic":
                diag_reg = _const(minsr_iso_damping, pdt) * jnp.eye(2 * n_w, dtype=pdt)
            else:
                diag_reg = jnp.diag(_const(1e-3, pdt) * jnp.diag(T_mat) + _const(1e-4, pdt))
            v_coeff = jax.scipy.linalg.solve(T_mat + diag_reg, rhs, assume_a="pos")
            dp_flat = inv_nw * (O.T @ v_coeff.astype(jdt)).astype(pdt)
            dp_flat = dp_flat * jnp.minimum(_const(1.0, pdt), _const(0.80, pdt) / (jnp.linalg.norm(dp_flat) + _const(1e-8, pdt)))
            _, unflatten = ravel_pytree(p)
            dp = unflatten(dp_flat)
            beta = _const(momentum_beta, pdt)
            new_opt = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state, dp)
            p = jax.tree_util.tree_map(lambda param, v: param - v, p, new_opt)

        elif optimizer == "streaming_kfac":
            d_chunks = d_flat.reshape(n_chunks, m)

            def kfac_chunk(acc, inp):
                g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc = acc
                rc, kc, dc = inp
                gv, gr, gi, fsq, Aw, Gw, gzrw, gziw = jax.vmap(
                    lambda rr, kv, de: _kfac_single_walker_stats(
                        p, rr, kv, de, L, n_e, n_up, atoms, charges, tdt, pdt
                    )
                )(rc, kc, dc)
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
                kfac_chunk, init_acc, (r_chunks, k_chunks, d_chunks)
            )
            grad_mean = jax.tree_util.tree_map(lambda x: x * inv_nw, g_sum)
            mu_re = jax.tree_util.tree_map(lambda x: x * inv_nw, gr_sum)
            mu_im = jax.tree_util.tree_map(lambda x: x * inv_nw, gi_sum)
            F_diag_cur = jax.tree_util.tree_map(
                lambda fs, mr, mi: jnp.maximum(fs * inv_nw - mr ** 2 - mi ** 2, _const(0.0, pdt)),
                f_sum, mu_re, mu_im,
            )
            A_cur = jax.tree_util.tree_map(lambda x: x * inv_nw, A_sum)
            G_cur = jax.tree_util.tree_map(lambda x: x * inv_nw, G_sum)
            if kfac_centered:
                G_centered = {}
                for k in G_cur.keys():
                    n_loc_k = _const(kfac_n_loc[k], pdt)
                    mr_k = gzr_sum[k] * inv_nw
                    mi_k = gzi_sum[k] * inv_nw
                    if mr_k.ndim == 1:
                        corr = n_loc_k * (jnp.outer(mr_k, mr_k) + jnp.outer(mi_k, mi_k))
                    else:
                        # Orbital heads: (n_det, n_sig) -> (n_det, n_sig, n_sig)
                        corr = n_loc_k * (
                            jnp.einsum("ki,kj->kij", mr_k, mr_k)
                            + jnp.einsum("ki,kj->kij", mi_k, mi_k)
                        )
                    G_centered[k] = G_cur[k] - corr
                G_cur = G_centered

            dp, new_opt = _kfac_solve_update(
                p, grad_mean, A_cur, G_cur, F_diag_cur, opt_state,
                damping=kfac_damping, cov_ema_decay=kfac_ema_decay,
                norm_constraint=kfac_norm_constraint, phys_dtype=pdt,
            )
            beta = _const(momentum_beta, pdt)
            vel = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state["vel"], dp)
            new_opt["vel"] = vel
            p = jax.tree_util.tree_map(lambda param, v: param - v, p, vel)

        elif optimizer == "streaming_cgsr":
            # Exact Matrix-Free Conjugate-Gradient SR via micro-batched Pass-2 JVP/VJP:
            # O(P) state, O(m * activations) transient workspace, ZERO O(2*N_w*P) or O(m*P) Jacobian!
            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
            tw_chunks = tw_idx_flat.reshape(n_chunks, m)
            d_chunks = d_flat.reshape(n_chunks, m)
            p_flat_ref, unflatten = ravel_pytree(p)

            # Pass 2A: exact per-twist mean Re/Im gradients AND exact variational gradient g_var in O(P) memory
            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw

            def mean_and_var_tw(inp_tw):
                r_tw, kv_tw, d_tw_i = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)
                dc_tw = d_tw_i.reshape(n_loc_c, mb_tw)

                def eval_mb(q, r_mb):
                    lps = jax.vmap(
                        lambda rr: ref_log_psi_complex(
                            q, rr, kv_tw, kv_tw, L, n_up, atoms=atoms, charges=charges,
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

            mu_re_tw, mu_im_tw, gv_tw = lax.map(mean_and_var_tw, (w_all, kvecs_arr, d_tw))
            rhs_g = jnp.mean(gv_tw, axis=0)                              # (P,) exact variational gradient
            lam_cg = _const(cg_damping, pdt)

            # Exact matrix-free Fubini-Study Hessian-vector product: (1/N_w O^T O + lam I) v
            def fs_matvec(v_flat):
                v_tree = unflatten(v_flat)
                mu_re_dot_v = mu_re_tw @ v_flat                          # (n_twists,)
                mu_im_dot_v = mu_im_tw @ v_flat                          # (n_twists,)

                def mv_chunk(acc, inp):
                    out_tree, q_re_sum, q_im_sum = acc
                    rc, kc, twc = inp

                    def f_mb(q):
                        lps = jax.vmap(
                            lambda rr, kv: ref_log_psi_complex(
                                q, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
                                trunk_dtype=tdt, phys_dtype=pdt,
                            )
                        )(rc, kc)
                        return jnp.real(lps).astype(pdt), jnp.imag(lps).astype(pdt)

                    _, (q_re, q_im) = jax.jvp(f_mb, (p,), (v_tree,))
                    qt_re = q_re - mu_re_dot_v[twc]
                    qt_im = q_im - mu_im_dot_v[twc]
                    _, vjp_fn = jax.vjp(f_mb, p)
                    (g_mb,) = vjp_fn((qt_re, qt_im))
                    out_tree = jax.tree_util.tree_map(lambda a, b: a + b.astype(pdt), out_tree, g_mb)
                    # Track exact per-twist residual sums for numerical zero-mean enforcement
                    q_re_sum = q_re_sum.at[twc].add(qt_re)
                    q_im_sum = q_im_sum.at[twc].add(qt_im)
                    return (out_tree, q_re_sum, q_im_sum), None

                z_tree = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x, dtype=pdt), p)
                z_tw = jnp.zeros((n_twists,), dtype=pdt)
                (sum_tree, qre_tw, qim_tw), _ = lax.scan(
                    mv_chunk, (z_tree, z_tw, z_tw), (r_chunks, k_chunks, tw_chunks)
                )
                sum_flat, _ = ravel_pytree(sum_tree)
                # Subtract tiny numerical drift sum_t (qre_tw[t] * mu_re_tw[t] + qim_tw[t] * mu_im_tw[t])
                corr_flat = (qre_tw @ mu_re_tw) + (qim_tw @ mu_im_tw)
                return inv_nw * (sum_flat.astype(pdt) - corr_flat) + lam_cg * v_flat

            # Conjugate Gradient solver (warm-startable via cg_mu)
            prev_dp_flat, _ = ravel_pytree(opt_state["vel"])
            x0 = _const(cg_mu, pdt) * prev_dp_flat.astype(pdt)
            r0 = rhs_g - (fs_matvec(x0) if cg_mu != 0.0 else jnp.zeros_like(rhs_g))
            p0 = r0
            rs0 = jnp.dot(r0, r0)
            tol_sq = _const(cg_tol ** 2, pdt) * jnp.maximum(jnp.dot(rhs_g, rhs_g), _const(1e-24, pdt))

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

            (dp_flat, _, _, _), _ = lax.scan(cg_body, (x0, r0, p0, rs0), None, length=int(cg_iters))
            dp_flat = dp_flat * jnp.minimum(_const(1.0, pdt), _const(0.80, pdt) / (jnp.linalg.norm(dp_flat) + _const(1e-8, pdt)))
            dp = unflatten(dp_flat)
            beta = _const(momentum_beta, pdt)
            vel = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state["vel"], dp)
            p = jax.tree_util.tree_map(lambda param, v: param - v, p, vel)
            new_opt = {"vel": vel, "step": opt_state["step"] + jnp.int32(1)}

        else:  # optimizer == "streaming_spring"
            # Pass 2A: exact per-twist mean Re/Im gradients in O(P) memory (scalar sum grad!)
            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
            if spring_shuffle:
                perm = jax.random.permutation(k_shuf, n_w)
                r_sp = r_flat[perm].reshape(n_chunks, m, n_e, 3)
                k_sp = k_flat[perm].reshape(n_chunks, m, kvecs_arr.shape[1], 3)
                d_sp = d_flat[perm].reshape(n_chunks, m)
                tw_sp = tw_idx_flat[perm].reshape(n_chunks, m)
            else:
                r_sp = r_chunks
                k_sp = k_chunks
                d_sp = d_flat.reshape(n_chunks, m)
                tw_sp = tw_idx_flat.reshape(n_chunks, m)

            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw

            def mean_grad_tw(inp_tw):
                r_tw, kv_tw = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)

                def sum_re_im(q, r_mb):
                    lps = jax.vmap(
                        lambda rr: ref_log_psi_complex(
                            q, rr, kv_tw, kv_tw, L, n_up, atoms=atoms, charges=charges,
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

            mu_re_tw, mu_im_tw = lax.map(mean_grad_tw, (w_all, kvecs_arr))  # (n_twists, P)

            # Pass 2B: Streaming Block-Kaczmarz SPRING (O(2*m*P) memory, never materializes 2*N_w*P!)
            prev_dp_flat, unflatten = ravel_pytree(opt_state["vel"])
            dp_init = _const(spring_mu, pdt) * prev_dp_flat.astype(pdt)
            lam_sp = _const(spring_damping, pdt)
            relax_sp = _const(spring_relax, pdt)
            inv_m = _const(1.0 / m, pdt)
            eye_2m = jnp.eye(2 * m, dtype=pdt)

            def spring_block_body(dp_cur, inp):
                rc, kc, dc, twc = inp
                g_re, g_im = jax.vmap(
                    lambda rr, kv: _log_psi_re_im_grads_single(p, rr, kv, L, n_up, atoms, tdt, pdt, charges=charges)
                )(rc, kc)
                u_re = _flatten_batch_tree(g_re).astype(pdt) - mu_re_tw[twc]
                u_im = _flatten_batch_tree(g_im).astype(pdt) - mu_im_tw[twc]
                O_blk = jnp.concatenate([u_re, u_im], axis=0)           # (2*m, P)
                rhs_blk = jnp.concatenate([_const(2.0, pdt) * jnp.real(dc),
                                           _const(2.0, pdt) * jnp.imag(dc)], axis=0)
                # Regularized Block-Kaczmarz SPRING projection onto current micro-batch
                T_blk = inv_m * (O_blk @ O_blk.T)
                reg_blk = jnp.diag(_const(1e-3, pdt) * jnp.diag(T_blk)) + lam_sp * eye_2m
                resid = rhs_blk - (O_blk @ dp_cur)
                xi = jax.scipy.linalg.solve(T_blk + reg_blk, resid, assume_a="pos")
                dp_next = dp_cur + (relax_sp * inv_m) * (O_blk.T @ xi)
                return dp_next, None

            dp_flat, _ = lax.scan(spring_block_body, dp_init, (r_sp, k_sp, d_sp, tw_sp))
            dp_flat = dp_flat * jnp.minimum(_const(1.0, pdt), _const(0.80, pdt) / (jnp.linalg.norm(dp_flat) + _const(1e-8, pdt)))
            dp = unflatten(dp_flat)
            p = jax.tree_util.tree_map(lambda param, d: param - lr_p * d, p, dp)
            new_opt = {"vel": dp, "step": opt_state["step"] + jnp.int32(1)}

        el_re = jnp.real(el_all).astype(pdt)
        e_mean = jnp.mean(el_re) / _const(n_e, pdt)
        v_mean = jnp.var(el_re) / _const(n_e, pdt)
        return (p, new_opt, w_all, ss_all, rng_k), (e_mean, v_mean)

    return jax.jit(step_body)


def make_vmc_train_block(spec, micro_batch, block_steps=10, coord_block_size=16,
                         scan_dets=False, momentum_beta=0.85, optimizer="minsr", **opt_kwargs):
    single_step = make_vmc_step(
        spec, micro_batch, coord_block_size=coord_block_size,
        scan_dets=scan_dets, momentum_beta=momentum_beta,
        optimizer=optimizer, **opt_kwargs,
    )

    @jax.jit
    def block_fn(carry, lr_val):
        return lax.scan(lambda c, _: single_step(c, lr_val), carry, None, length=int(block_steps))

    return block_fn


def make_burnin_fn(spec, micro_batch, burnin_steps=20, step_size=0.40):
    L = _spec_lattice(spec)
    atoms, charges = spec["atoms"], spec.get("charges")
    n_up = int(spec["n_up"])
    n_twists, n_walkers = int(spec["n_twists"]), int(spec["n_walkers"])
    kvecs_arr = spec["kvecs_arr"]
    tdt, pdt = _spec_dtypes(spec)

    mcmc_twist = make_mcmc_fn(
        lambda p, rr, kv: ref_log_psi_complex(
            p, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        L, n_walkers, int(burnin_steps), dtype=pdt, micro_batch=micro_batch,
    )

    @jax.jit
    def burnin(params, w_all, rng_k):
        ss = jnp.full((n_twists,), step_size, dtype=pdt)
        w_out, _, acc = jax.vmap(lambda rw, kv, s, kk: mcmc_twist(params, rw, kv, s, kk))(
            w_all, kvecs_arr, ss, jax.random.split(rng_k, n_twists)
        )
        return w_out, jnp.mean(acc)

    return burnin


def make_sharded_vmc_step(spec, micro_batch, n_devices=None, coord_block_size=16,
                          scan_dets=False, momentum_beta=0.85, optimizer="minsr",
                          kfac_damping=1e-3, kfac_ema_decay=0.95, kfac_norm_constraint=1e-3,
                          kfac_centered=False):
    """Exact data-parallel multi-GPU VMC step supporting both ``minsr`` and ``streaming_kfac``."""
    if optimizer not in ("minsr", "streaming_kfac"):
        raise ValueError("make_sharded_vmc_step supports optimizer in ('minsr', 'streaming_kfac')")

    n_dev = int(jax.local_device_count() if n_devices is None else n_devices)
    n_e, n_up = int(spec["n_e"]), int(spec["n_up"])
    n_dn = n_e - n_up
    L = _spec_lattice(spec)
    atoms, charges, ew = spec["atoms"], spec.get("charges"), spec["ewald"]
    kvecs_arr = spec["kvecs_arr"]
    n_twists, n_walkers = int(spec["n_twists"]), int(spec["n_walkers"])
    tdt, pdt = _spec_dtypes(spec)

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

    kfac_n_loc = {}
    for wk, _ in _kfac_dense_pairs(spec["params"]):
        kfac_n_loc[wk] = float(n_e * n_e) if wk.startswith("w2") else float(n_e)
    for ok in ("orb_up_re", "orb_up_im"):
        kfac_n_loc[ok] = float(n_up)
    for ok in ("orb_dn_re", "orb_dn_im"):
        kfac_n_loc[ok] = float(n_dn)

    mcmc_twist_loc = make_mcmc_fn(
        lambda p, rr, kv: ref_log_psi_complex(
            p, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        L, n_loc_per_tw, int(spec["mcmc_steps"]), dtype=pdt, micro_batch=m,
    )
    ring_perm = [(i, (i + 1) % n_dev) for i in range(n_dev)]

    def sharded_step(carry, lr_val):
        p, opt_state, w_loc, ss_all, rng_k = carry
        lr_p = jnp.asarray(lr_val, dtype=pdt)
        dev_idx = lax.axis_index("dev")

        rng_k, k_mc = jax.random.split(rng_k)
        w_loc, _, acc_loc = jax.vmap(lambda rw, kv, ss, kk: mcmc_twist_loc(p, rw, kv, ss, kk))(
            w_loc, kvecs_arr, ss_all, jax.random.split(k_mc, n_twists)
        )
        mean_acc = lax.pmean(acc_loc, "dev") if n_dev > 1 else acc_loc
        ss_next = jnp.where(mean_acc > 0.55, ss_all * 1.02, jnp.where(mean_acc < 0.45, ss_all * 0.98, ss_all))

        r_flat = w_loc.reshape(n_loc_total, n_e, 3)
        k_flat = jnp.repeat(kvecs_arr, n_loc_per_tw, axis=0)
        r_chunks = r_flat.reshape(n_chunks, m, n_e, 3)
        k_chunks = k_flat.reshape(n_chunks, m, kvecs_arr.shape[1], 3)

        def el_chunk(pp, rc, kc):
            def el_one(rr, kv):
                pe = _potential_energy(rr, atoms, ew, charges=charges)
                ke = analytical_ke(
                    pp, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
                    trunk_dtype=tdt, phys_dtype=pdt,
                    coord_block_size=coord_block_size, scan_dets=scan_dets,
                )
                return ke + pe
            return jax.vmap(el_one)(rc, kc)

        _, el_chunks = lax.scan(lambda _, inp: (None, el_chunk(p, inp[0], inp[1])), None, (r_chunks, k_chunks))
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

        if optimizer == "minsr":
            def grad_chunk(pp, rc, kc):
                g_re, g_im = jax.vmap(
                    lambda rr, kv: _log_psi_re_im_grads_single(pp, rr, kv, L, n_up, atoms, tdt, pdt, charges=charges)
                )(rc, kc)
                return _flatten_batch_tree(g_re).astype(pdt), _flatten_batch_tree(g_im).astype(pdt)

            _, (g_re_c, g_im_c) = lax.scan(
                lambda _, inp: (None, grad_chunk(p, inp[0], inp[1])), None, (r_chunks, k_chunks)
            )
            O_re_loc = g_re_c.reshape(n_twists, n_loc_per_tw, -1)
            O_im_loc = g_im_c.reshape(n_twists, n_loc_per_tw, -1)

            mu_re = jnp.mean(O_re_loc, axis=1, keepdims=True)
            mu_im = jnp.mean(O_im_loc, axis=1, keepdims=True)
            if n_dev > 1:
                mu_re = lax.pmean(mu_re, "dev")
                mu_im = lax.pmean(mu_im, "dev")
            U_re_loc = (O_re_loc - mu_re).reshape(n_loc_total, -1)
            U_im_loc = (O_im_loc - mu_im).reshape(n_loc_total, -1)

            U_loc = jnp.concatenate([U_re_loc, U_im_loc], axis=0)
            B_loc = 2 * n_loc_total
            d_loc_flat = d_loc.reshape(-1)
            rhs_loc = jnp.concatenate([_const(2.0, pdt) * jnp.real(d_loc_flat),
                                       _const(2.0, pdt) * jnp.imag(d_loc_flat)], axis=0)

            inv_nw = _const(1.0 / n_w, pdt)
            if n_dev == 1:
                T_mat = inv_nw * (U_loc @ U_loc.T)
                rhs_g = rhs_loc
            else:
                T_row_blocks = jnp.zeros((n_dev, B_loc, B_loc), dtype=pdt)
                U_buf = U_loc
                for step_s in range(n_dev):
                    src_dev = (dev_idx - step_s) % n_dev
                    blk = inv_nw * (U_loc @ U_buf.T)
                    T_row_blocks = T_row_blocks.at[src_dev].set(blk)
                    if step_s < n_dev - 1:
                        U_buf = lax.ppermute(U_buf, "dev", ring_perm)
                T_row_slab = T_row_blocks.transpose(1, 0, 2).reshape(B_loc, n_dev * B_loc)
                T_mat = lax.all_gather(T_row_slab, "dev", axis=0).reshape(n_dev * B_loc, n_dev * B_loc)
                rhs_g = lax.all_gather(rhs_loc, "dev", axis=0).reshape(n_dev * B_loc)

            diag_reg = jnp.diag(_const(1e-3, pdt) * jnp.diag(T_mat) + _const(1e-4, pdt))
            v_coeff = jax.scipy.linalg.solve(T_mat + diag_reg, rhs_g, assume_a="pos")
            if n_dev == 1:
                dp_flat = inv_nw * (U_loc.T @ v_coeff)
            else:
                v_loc = lax.dynamic_slice_in_dim(v_coeff, dev_idx * B_loc, B_loc, axis=0)
                dp_flat = lax.psum(inv_nw * (U_loc.T @ v_loc), "dev")

            dp_flat = dp_flat * jnp.minimum(_const(1.0, pdt), _const(0.80, pdt) / (jnp.linalg.norm(dp_flat) + _const(1e-8, pdt)))
            _, unflatten = ravel_pytree(p)
            dp = unflatten(dp_flat)
            beta = _const(momentum_beta, pdt)
            new_opt = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state, dp)
            p = jax.tree_util.tree_map(lambda param, v: param - v, p, new_opt)

        else:  # optimizer == "streaming_kfac"
            d_chunks = d_loc.reshape(n_chunks, m)

            def kfac_chunk(acc, inp):
                g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc = acc
                rc, kc, dc = inp
                gv, gr, gi, fsq, Aw, Gw, gzr_w, gzi_w = jax.vmap(
                    lambda rr, kv, de: _kfac_single_walker_stats(
                        p, rr, kv, de, L, n_e, n_up, atoms, charges, tdt, pdt
                    )
                )(rc, kc, dc)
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
                kfac_chunk, init_acc, (r_chunks, k_chunks, d_chunks)
            )
            inv_loc = _const(1.0 / n_loc_total, pdt)
            grad_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, g_sum)
            mu_re_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, gr_sum)
            mu_im_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, gi_sum)
            fsq_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, f_sum)
            A_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, A_sum)
            G_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, G_sum)
            gzr_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, gzr_sum)
            gzi_loc = jax.tree_util.tree_map(lambda x: x * inv_loc, gzi_sum)

            if n_dev > 1:
                grad_mean = lax.pmean(grad_loc, "dev")
                mu_re = lax.pmean(mu_re_loc, "dev")
                mu_im = lax.pmean(mu_im_loc, "dev")
                fsq_mean = lax.pmean(fsq_loc, "dev")
                A_cur = lax.pmean(A_loc, "dev")
                G_cur = lax.pmean(G_loc, "dev")
                gzr_mean = lax.pmean(gzr_loc, "dev")
                gzi_mean = lax.pmean(gzi_loc, "dev")
            else:
                grad_mean, mu_re, mu_im, fsq_mean, A_cur, G_cur, gzr_mean, gzi_mean = (
                    grad_loc, mu_re_loc, mu_im_loc, fsq_loc, A_loc, G_loc, gzr_loc, gzi_loc
                )

            if kfac_centered:
                G_centered = {}
                for k in G_cur.keys():
                    n_loc_k = _const(kfac_n_loc[k], pdt)
                    mr_k, mi_k = gzr_mean[k], gzi_mean[k]
                    if mr_k.ndim == 1:
                        corr = n_loc_k * (jnp.outer(mr_k, mr_k) + jnp.outer(mi_k, mi_k))
                    else:
                        corr = n_loc_k * (
                            jnp.einsum("ki,kj->kij", mr_k, mr_k)
                            + jnp.einsum("ki,kj->kij", mi_k, mi_k)
                        )
                    G_centered[k] = G_cur[k] - corr
                G_cur = G_centered

            F_diag_cur = jax.tree_util.tree_map(
                lambda fs, mr, mi: jnp.maximum(fs - mr ** 2 - mi ** 2, _const(0.0, pdt)),
                fsq_mean, mu_re, mu_im,
            )
            dp, new_opt = _kfac_solve_update(
                p, grad_mean, A_cur, G_cur, F_diag_cur, opt_state,
                damping=kfac_damping, cov_ema_decay=kfac_ema_decay,
                norm_constraint=kfac_norm_constraint, phys_dtype=pdt,
            )
            beta = _const(momentum_beta, pdt)
            vel = jax.tree_util.tree_map(lambda v, d: beta * v + lr_p * d, opt_state["vel"], dp)
            new_opt["vel"] = vel
            p = jax.tree_util.tree_map(lambda param, v: param - v, p, vel)

        el_re = jnp.real(el_global).astype(pdt)
        e_mean = jnp.mean(el_re) / _const(n_e, pdt)
        v_mean = jnp.var(el_re) / _const(n_e, pdt)
        return (p, new_opt, w_loc, ss_next, rng_k), (e_mean, v_mean)

    return jax.pmap(sharded_step, axis_name="dev", in_axes=(0, None))


def init_carry(spec, step_size=0.50, optimizer="minsr"):
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}")
    p = spec["params"]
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
    return (p, opt_state, spec["walkers"], ss, jax.random.PRNGKey(int(spec["seed"]) + 100))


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


# =============================================================================
# 7. Flyvbjerg-Petersen Reblocking Statistical Analysis for Unbiased Inference
# =============================================================================

def flyvbjerg_petersen_reblock(series):
    """Flyvbjerg-Petersen (1989) reblocking error analysis for correlated MCMC energy series.

    Returns dict with mean, naive_se, optimal_se, tau_int (autocorrelation time),
    n_eff, optimal_block_level, and the full reblocking curve.
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 4:
        return {
            "n_samples": int(n),
            "mean": float(np.mean(x)) if n > 0 else float("nan"),
            "naive_se": float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
            "optimal_se": float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
            "tau_int": 1.0,
            "n_eff": float(n),
            "optimal_level": 0,
            "curve": [],
        }

    mean_val = float(np.mean(x))
    cur = x.copy()
    curve = []
    level = 0
    while len(cur) >= 4:
        m = len(cur)
        var_m = float(np.var(cur, ddof=1))
        se = math.sqrt(var_m / m)
        se_err = se / math.sqrt(2.0 * (m - 1))
        curve.append({"level": level, "block_size": 1 << level, "n_blocks": int(m),
                      "se": se, "se_err": se_err})
        m_even = (m // 2) * 2
        cur = 0.5 * (cur[:m_even:2] + cur[1:m_even:2])
        level += 1

    # Wolff / Flyvbjerg-Petersen plateau selection: first level where B^3 > 2 * n * (se/se0)^4
    se0 = max(curve[0]["se"], 1e-30)
    opt_idx = len(curve) - 1
    for idx, entry in enumerate(curve):
        b = entry["block_size"]
        ratio = entry["se"] / se0
        if (b ** 3) > 2.0 * n * (ratio ** 4):
            opt_idx = idx
            break
    # Also avoid noisy tail with < 8 blocks if an earlier plateau exists
    if curve[opt_idx]["n_blocks"] < 8 and len(curve) > 1:
        valid = [i for i, e in enumerate(curve) if e["n_blocks"] >= 8]
        if valid:
            opt_idx = max(valid, key=lambda i: curve[i]["se"])

    opt = curve[opt_idx]
    tau_int = max(1.0, (opt["se"] / se0) ** 2)
    return {
        "n_samples": int(n),
        "mean": mean_val,
        "naive_se": float(se0),
        "optimal_se": float(opt["se"]),
        "optimal_se_err": float(opt["se_err"]),
        "tau_int": float(tau_int),
        "n_eff": float(n / tau_int),
        "optimal_level": int(opt["level"]),
        "optimal_block_size": int(opt["block_size"]),
        "curve": curve,
    }
