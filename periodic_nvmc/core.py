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

3. True Mixed Precision, Shared Periodic Geometry Fusion & Adaptive Tiled complex128 LU Jacobi Trace:
   - ``float64``    : Reference all-float64 / complex128 pipeline.
   - ``mixed_fp32`` : Production mode — C^inf trunk & Forward-Laplacian
                      activations/tangents in float32 (reusing precomputed
                      periodic metric geometry cast from float64), while master
                      weights, coordinates, Ewald, Kato Jastrow, complex128 LU
                      Jacobi trace, MCMC, radial 5*MAD clipping, and curvature
                      solves stay float64.
   - ``pure_fp32``  : Optional ablation mode (all float32 / complex64).
   - ``bloch_strategy="auto"``: Backend-aware dispatch between the cache-resident
                      Zero-Transpose Left-Contracted Adaptive-Tile Bloch kernel
                      (``left_tiled``, supporting both vectorized and
                      ``scan_dets=True`` O(n_sigma^2 * C_b) determinant-scanned
                      modes with zero kinematics recomputation, GPU tile target
                      ``C_b=32`` in ``[16, 64]`` and CPU target ``C_b=16`` in
                      ``[8, 32]``) and the unblocked ``U_ikpd`` kernel
                      (``unblocked``) for intermediate non-scanned sizes.
   - Shared periodic geometry in ``ref_log_psi_complex`` computes upper-triangle
                      symmetric e-e and single-pass e-N periodic distances once
                      per walker across trunk, envelope, and Kato Jastrow
                      (accelerating MCMC, Pass-2 VJP, KFAC, SPRING, CG-SR, and
                      MinSR), with optional ``donate_carry=True`` buffer
                      donation in ``make_vmc_step`` / ``make_vmc_train_block``
                      / ``make_sharded_vmc_step``.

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
import warnings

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
MINSR_DAMPING_MODES = ("isotropic", "adaptive", "lm")
BLOCH_STRATEGIES = ("auto", "left_tiled", "unblocked")
MCMC_PROPOSALS = ("isotropic", "core_valence_aniso", "auto")
CLIP_MODES = ("l2", "fubini_study")


def _cast_nested(obj, dt):
    """Recursively cast nested tuples of JAX arrays to ``dt`` (preserving ``None``)."""
    if obj is None:
        return None
    if isinstance(obj, tuple):
        return tuple(_cast_nested(x, dt) for x in obj)
    return obj.astype(dt)


def _choose_exact_divisor(n, target, min_b=8, max_b=32):
    """Pick an exact divisor of ``n`` in ``[min_b, max_b]`` closest to ``target`` (0 padding)."""
    lo = max(1, min(int(min_b), int(n)))
    hi = min(int(max_b), int(n))
    best = None
    best_dist = 10 ** 9
    for d in range(lo, hi + 1):
        if int(n) % d == 0:
            dist = abs(d - int(target))
            if dist < best_dist:
                best_dist = dist
                best = d
    if best is not None:
        return best
    return min(max(int(target), 1), int(n))


def _resolve_coord_block_size(n_coords, coord_block_size=None, backend=None):
    """Choose backend-aware coordinate tile C_b (exact divisor when possible, 0 padding).

    When ``coord_block_size`` is ``None`` or ``<= 0``, selects GPU-friendly tiles
    (target 32 in [16, 64]) on GPU backends and L2/L3-cache-friendly tiles
    (target 16 in [8, 32]) on CPU/TPU backends. Explicit positive values are
    respected as the target tile size.
    """
    if coord_block_size is None or int(coord_block_size) <= 0:
        is_gpu = (jax.default_backend() == "gpu") if backend is None else (str(backend).lower() == "gpu")
        if is_gpu:
            return _choose_exact_divisor(n_coords, target=32, min_b=16, max_b=64)
        return _choose_exact_divisor(n_coords, target=16, min_b=8, max_b=32)
    target_cb = max(1, int(coord_block_size))
    return _choose_exact_divisor(n_coords, target=target_cb, min_b=min(8, target_cb), max_b=max(32, target_cb))


def _select_bloch_strategy(n_e, n_sigma, n_det, d1, dt, bloch_strategy="auto", c_max=32,
                           scan_dets=False, backend=None):
    """Select between ``left_tiled`` (cache/HBM-resident contract-first) and ``unblocked`` Bloch kernels."""
    if bloch_strategy not in BLOCH_STRATEGIES:
        raise ValueError(f"bloch_strategy must be one of {BLOCH_STRATEGIES}, got {bloch_strategy!r}")
    if bloch_strategy != "auto":
        return bloch_strategy
    if scan_dets:
        return "left_tiled"
    n_coords = 3 * int(n_e)
    cplx_bytes = 16 if jnp.finfo(jnp.dtype(dt)).bits == 64 else 8
    u_bytes = int(n_det) * int(n_sigma) * int(n_sigma) * int(d1) * cplx_bytes
    is_gpu = (jax.default_backend() == "gpu") if backend is None else (str(backend).lower() == "gpu")
    thresh_bytes = (4 if is_gpu else 8) * 1024 * 1024
    if u_bytes >= thresh_bytes:
        return "left_tiled"
    if n_coords <= int(c_max) and int(d1) >= n_coords:
        return "left_tiled"
    if u_bytes >= 4 * 1024 * 1024 and int(d1) >= 2 * n_coords:
        return "left_tiled"
    return "unblocked"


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


def _resolve_dot_precision(prec_arg):
    """Map user-facing Gram matmul precision option to lax.Precision (or None to inherit global)."""
    if prec_arg is None:
        return None
    if isinstance(prec_arg, lax.Precision):
        return prec_arg
    if isinstance(prec_arg, str):
        key = prec_arg.strip().lower()
        if key in ("none", "inherit", "auto", ""):
            return None
        if key in ("highest", "ieee", "fp32", "f32"):
            return lax.Precision.HIGHEST
        if key == "high":
            return lax.Precision.HIGH
        if key in ("default", "tf32", "tensorfloat32"):
            return lax.Precision.DEFAULT
    raise ValueError(
        f"minsr_gram_precision must be None, 'highest', 'high', or 'default'/'tf32', got {prec_arg!r}"
    )


def _detect_device_memory_limit_gb():
    """Query live JAX visible per-device memory limit in GiB (returns None on CPU or if unavailable)."""
    try:
        if jax.default_backend() == "cpu":
            return None
        devs = jax.local_devices()
        if not devs:
            return None
        limits = []
        for d in devs:
            st = d.memory_stats()
            if st and st.get("bytes_limit", 0) > 0:
                limits.append(float(st["bytes_limit"]) / (1024.0 ** 3))
        return float(min(limits)) if limits else None
    except Exception:
        return None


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


# =============================================================================
# 2. C^inf Smooth Periodic Geometry, Heteronuclear Kato Cusp & Production Trunk
# =============================================================================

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


def _compute_f1_f2(r_t, L_t, n_up, atoms_t=None, charges_t=None, include_z=False,
                   ee_geom_pre=None, en_geom_pre=None, s1_pre=None):
    dt = r_t.dtype
    n_e = r_t.shape[0]
    if s1_pre is None or ee_geom_pre is None or (atoms_t is not None and en_geom_pre is None):
        _, _, L_inv_T, M, _ = _lattice_tensors(L_t, dt)
    else:
        L_inv_T = M = None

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
    h1_up_m = jnp.broadcast_to(jnp.mean(h1[:n_up], axis=0, keepdims=True), h1.shape)
    h1_dn_m = jnp.broadcast_to(jnp.mean(h1[n_up:], axis=0, keepdims=True), h1.shape)
    h2_up_m = jnp.mean(h2[:, :n_up], axis=1)
    h2_dn_m = jnp.mean(h2[:, n_up:], axis=1)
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

    f1, f2 = _compute_f1_f2(
        r_t, L_t, n_up, atoms_t=atoms_t, charges_t=charges_t, include_z=include_z,
        ee_geom_pre=ee_geom_pre, en_geom_pre=en_geom_pre, s1_pre=s1_pre,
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
        z_arr = _normalize_charges(atoms_p, charges, dt)
        if dsq_en_pre is None:
            _, _, dsq_en = ref_periodic_sin_cos_dist(r_p[:, None, :] - atoms_p[None, :, :], L_p)
        else:
            dsq_en = dsq_en_pre.astype(dt)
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
        acts["orb_up_re"] = h1[:n_up].astype(pdt)
        acts["orb_up_im"] = h1[:n_up].astype(pdt)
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
    su, lu = jnp.linalg.slogdet(A_up)
    sd, ld = jnp.linalg.slogdet(A_dn)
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


# =============================================================================
# 3. Analytic Pair-Sparse Forward Laplacian + Coordinate-Blocked complex128 LU
# =============================================================================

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


def _f1_and_derivs(r, L, atoms, charges=None, include_z=False, lat=None,
                   en_base=None, en_005=None, s1_pre=None):
    """Exact closed-form 1-electron features, Jacobian (n_e, 3, c1), and Laplacian."""
    dt = r.dtype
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
        n_e, n_a = r.shape[0], atoms.shape[0]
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
        n_e = r.shape[0]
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

    inv_ne = _const(1.0 / n_e, dt)
    inv_up = _const(1.0 / max(n_up, 1), dt)
    inv_dn = _const(1.0 / max(n_dn, 1), dt)
    zero = jnp.zeros((), dt)
    diag_idx = jnp.arange(n_e)

    v_f1, J_f1, L_f1 = _f1_and_derivs(
        r_t, L_t, atoms_t, charges=charges_t, include_z=include_z,
        lat=lat, en_base=en_base, en_005=en_005, s1_pre=s1_pre,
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
            diag_h2 = jnp.sum(J_h2, axis=1) @ ((inv_ne) * w_h2m)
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

            vh1_u_1d = jnp.mean(vh1[:n_up], axis=0)
            vh1_d_1d = jnp.mean(vh1[n_up:], axis=0)
            lh1_u_1d = jnp.mean(lap_h1[:n_up], axis=0)
            lh1_d_1d = jnp.mean(lap_h1[n_up:], axis=0)
            vh2_u = jnp.mean(vh2[:, :n_up], axis=1)
            vh2_d = jnp.mean(vh2[:, n_up:], axis=1)
            lh2_u = (2.0 * inv_up) * jnp.sum(L_h2[:, :n_up], axis=1)
            lh2_d = (2.0 * inv_dn) * jnp.sum(L_h2[:, n_up:], axis=1)

            z_lin = (vh1 @ w_self + vh2_u @ w_h2u + vh2_d @ w_h2d
                     + (vh1_u_1d @ w_h1u + vh1_d_1d @ w_h1d + b1)[None, :])
            l_lin = (lap_h1 @ w_self + lh2_u @ w_h2u + lh2_d @ w_h2d
                     + (lh1_u_1d @ w_h1u + lh1_d_1d @ w_h1d)[None, :])
            res1 = jnp.tanh(z_lin)
            tz_p = 1.0 - res1 ** 2
            tz_pp = -2.0 * res1 * tz_p

            J_h2_u = J_h2[:, :n_up]
            J_h2_d = J_h2[:, n_up:]
            diag_h2 = jnp.sum(J_h2_u, axis=1) @ w_h2u_pos + jnp.sum(J_h2_d, axis=1) @ w_h2d_pos

            if idx == 0:
                gz_diag = J_h1_loc @ w_self + diag_h2
                gz_h1u = J_h1_loc[:n_up] @ (inv_up * w_h1u)
                gz_h1d = J_h1_loc[n_up:] @ (inv_dn * w_h1d)
                off_u = gz_h1u[None, :, :, :] - J_h2_u @ w_h2u_pos
                off_d = gz_h1d[None, :, :, :] - J_h2_d @ w_h2d_pos
                gz = jnp.concatenate([off_u, off_d], axis=1).at[diag_idx, diag_idx].add(gz_diag)
                grad_h1 = (tz_p[:, None, None, :] * gz).at[diag_idx, diag_idx].add(J_h1_loc)
            else:
                gh1_u_vec = jnp.mean(grad_h1[:n_up], axis=0)
                gh1_d_vec = jnp.mean(grad_h1[n_up:], axis=0)
                gh1_m = gh1_u_vec @ w_h1u + gh1_d_vec @ w_h1d
                off_u = gh1_m[:n_up][None, :, :, :] - J_h2_u @ w_h2u_pos
                off_d = gh1_m[n_up:][None, :, :, :] - J_h2_d @ w_h2d_pos
                gz_self = (grad_h1 @ w_self).at[diag_idx, diag_idx].add(diag_h2)
                gz = gz_self + jnp.concatenate([off_u, off_d], axis=1)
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


def _spin_bloch_derivs_left_tiled(r, h1, grad_h1, lap_h1, orb_re, orb_im, bf_shift, kvecs,
                                  v_env, grad_env, lap_env, offset, n_sigma, has_atoms,
                                  phys_dtype=None, coord_block_size=None, scan_dets=False):
    """Exact complex LU Jacobi trace via zero-transpose left-contracted coordinate tiling.

    Eliminates O(n_det * n_sigma^2 * d1) materialization of U_ikpd by contracting d1
    first into backend-adaptive coordinate tiles C_b (GPU target 32 in [16, 64];
    CPU target 16 in [8, 32]) with contiguous innermost C_b reductions and
    chunk-local G_ibb / C_ibd accumulation.

    When ``scan_dets=True``, scans over determinants ``k in [0, n_det)`` inside
    each coordinate block while computing shared kinematics (``gh_b``, ``gre_b``,
    ``G_ibb``, ``C_ibd``, ``dtheta``) only ONCE per coordinate block, cutting
    peak Bloch workspace memory from O(n_det * n_sigma^2 * C_b) to
    O(n_sigma^2 * C_b) (up to n_det x VRAM savings on 108e-128e GPU batches).
    """
    n_e = r.shape[0]
    n_coords = 3 * n_e
    n_det = orb_re.shape[0]
    d1 = h1.shape[-1]
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    cdt = cplx_of(dt)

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
    T = M * phase[None, :, :]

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
    if has_atoms:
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

    if scan_dets:
        P_re_T_2d = P_re.T[:, :, None]
        P_im_T_2d = P_im.T[:, :, None]
        W_ri_det = jnp.stack([orb_re_dt, orb_im_dt], axis=1).reshape(n_det, 2 * n_sigma, d1)
    else:
        W_ri_left = jnp.stack([orb_re_dt, orb_im_dt], axis=0).reshape(2 * n_det * n_sigma, d1)

    def _prep_gre(gh_b_raw, cm_b, ca_b, val_b):
        gh_b = gh_b_raw.astype(dt)
        is_self = (idx_s[:, None] == cm_b[None, :]) & val_b[None, :]
        eye_a = (arange3[:, None] == ca_b[None, :]).astype(dt)
        gre_b = (bf_T @ gh_b.reshape(d1, n_sigma * C_b)).reshape(3, n_sigma, C_b) + (
            eye_a[:, None, :] * is_self[None, :, :].astype(dt)
        )
        return gh_b, gre_b

    def _eval_block(gh_b, gre_b):
        gh_2d = gh_b.reshape(d1, n_sigma * C_b)
        dtheta = (kv @ gre_b.reshape(3, n_sigma * C_b)).reshape(n_sigma, n_sigma, C_b)

        if scan_dets:
            def _det_body(_, det_xs):
                W_k, T_inv_T_k, T_re_T_k, T_im_T_k = det_xs
                dM_ri_k = (W_k @ gh_2d).reshape(2, n_sigma, n_sigma, C_b)
                dT_re_k = P_re_T_2d * dM_ri_k[0] - P_im_T_2d * dM_ri_k[1] - T_im_T_k * dtheta
                dT_im_k = P_re_T_2d * dM_ri_k[1] + P_im_T_2d * dM_ri_k[0] + T_re_T_k * dtheta
                dT_c_k = lax.complex(dT_re_k, dT_im_k).astype(cdt).reshape(n_sigma, n_sigma * C_b)
                B_T_k = (T_inv_T_k @ dT_c_k).reshape(n_sigma, n_sigma, C_b)
                g_k = jnp.sum(B_T_k[diag_s, diag_s, :], axis=0)
                tr_k = jnp.sum(B_T_k * jnp.swapaxes(B_T_k, 0, 1))
                return None, (g_k, tr_k)

            _, (g_c, tr_c) = lax.scan(_det_body, None, (W_ri_det, T_inv_T, T_re_T, T_im_T))
            return g_c, tr_c

        dM_ri = (W_ri_left @ gh_2d).reshape(2, n_det, n_sigma, n_sigma, C_b)
        dT_re = P_re_T * dM_ri[0] - P_im_T * dM_ri[1] - T_im_T * dtheta[None, :, :, :]
        dT_im = P_re_T * dM_ri[1] + P_im_T * dM_ri[0] + T_re_T * dtheta[None, :, :, :]
        dT_c = lax.complex(dT_re, dT_im).astype(cdt).reshape(n_det, n_sigma, n_sigma * C_b)

        B_T = jnp.matmul(T_inv_T, dT_c).reshape(n_det, n_sigma, n_sigma, C_b)
        g_c = jnp.sum(B_T[:, diag_s, diag_s, :], axis=1)
        tr_c = jnp.sum(B_T * jnp.swapaxes(B_T, 1, 2), axis=(1, 2, 3))
        return g_c, tr_c

    if n_blocks == 1:
        gh_b, gre_b = _prep_gre(gh_blks[0], cm_blks[0], ca_blks[0], valid_blks[0])
        G_ibb = jnp.einsum("bic,aic->iba", gre_b, gre_b)
        C_ibd = jnp.einsum("bic,dic->ibd", gre_b, gh_b)
        g_blk, tr_BT2 = _eval_block(gh_b, gre_b)
        grad_logdet_T = g_blk[:, :n_coords]
    else:
        def _scan_body(acc, xs):
            tr_acc, G_acc, C_acc = acc
            gh_b_raw, cm_b, ca_b, val_b = xs
            gh_b, gre_b = _prep_gre(gh_b_raw, cm_b, ca_b, val_b)
            G_b = jnp.einsum("bic,aic->iba", gre_b, gre_b)
            C_b_loc = jnp.einsum("bic,dic->ibd", gre_b, gh_b)
            g_b, tr_b = _eval_block(gh_b, gre_b)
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
    lap_logdet = tr_lap_T - tr_BT2

    if has_atoms:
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
                       bloch_strategy="auto"):
    """Exact complex LU Jacobi trace with adaptive left-tiled / unblocked dispatch."""
    n_e = r.shape[0]
    n_coords = 3 * n_e
    n_det = orb_re.shape[0]
    d1 = h1.shape[-1]
    dt = r.dtype if phys_dtype is None else jnp.dtype(phys_dtype)
    cdt = cplx_of(dt)

    strategy = _select_bloch_strategy(
        n_e, n_sigma, n_det, d1, dt, bloch_strategy=bloch_strategy, scan_dets=scan_dets
    )
    if strategy == "left_tiled":
        return _spin_bloch_derivs_left_tiled(
            r, h1, grad_h1, lap_h1, orb_re, orb_im, bf_shift, kvecs,
            v_env, grad_env, lap_env, offset, n_sigma, has_atoms,
            phys_dtype=dt, coord_block_size=coord_block_size, scan_dets=scan_dets,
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
    T = M * phase[None, :, :]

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
    if has_atoms:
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

    grad_logdet_T = (
        jnp.sum(B_re[diag_s, :, diag_s, :], axis=0)
        + 1j * jnp.sum(B_im[diag_s, :, diag_s, :], axis=0)
    ).astype(cdt)

    tr_BT2_re = jnp.einsum("ikpc,pkic->k", B_re, B_re) - jnp.einsum("ikpc,pkic->k", B_im, B_im)
    tr_BT2_im = _const(2.0, dt) * jnp.einsum("ikpc,pkic->k", B_re, B_im)
    tr_BT2 = (tr_BT2_re + 1j * tr_BT2_im).astype(cdt)

    P_inv_phase = jnp.swapaxes(T_inv, -1, -2) * phase[None, :, :]
    C_ibd = jnp.einsum("icb,icd->ibd", grad_r_eff, gh_p)
    CK_ijd = jnp.einsum("ibd,jb->ijd", C_ibd, kv)
    PC_kjd = jnp.einsum("kij,ijd->kjd", P_inv_phase, CK_ijd)
    tr_cross = jnp.sum(PC_kjd * orb_c, axis=(1, 2))
    lap_T_nop = lap_M + M * (1j * lap_theta - grad_sq_theta)[None, :, :]
    tr_lap_T = jnp.sum(P_inv_phase * lap_T_nop, axis=(1, 2)) + (_const(2.0, dt) * 1j) * tr_cross
    lap_logdet = tr_lap_T - tr_BT2

    if has_atoms:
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
    v_env, grad_env, lap_env = _env_derivs(
        r, atoms, L, params["env_scale"], charges=charges, phys_dtype=pdt, en_005=en_005_p
    )
    la_u, sg_u, g_u, l_u = _spin_bloch_derivs(
        r, vh1, grad_h1, lap_h1, params["orb_up_re"], params["orb_up_im"],
        params["bf_shift"], kvecs_up, v_env, grad_env, lap_env,
        0, n_up, has_atoms, phys_dtype=pdt, coord_block_size=coord_block_size,
        scan_dets=scan_dets, bloch_strategy=bloch_strategy,
    )
    la_d, sg_d, g_d, l_d = _spin_bloch_derivs(
        r, vh1, grad_h1, lap_h1, params["orb_dn_re"], params["orb_dn_im"],
        params["bf_shift"], kvecs_dn, v_env, grad_env, lap_env,
        n_up, n_dn, has_atoms, phys_dtype=pdt, coord_block_size=coord_block_size,
        scan_dets=scan_dets, bloch_strategy=bloch_strategy,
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
                       lr=1.0, phys_dtype=F64):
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

    # KL trust-region norm constraint (Martens & Grosse / FermiNet / DeepSolid):
    # lr^2 * g^T dp <= norm_constraint
    sq_norm = sum(
        jnp.sum(grad_mean[k].astype(phys_dtype) * dp[k])
        for k in params.keys()
    )
    sq_norm = jnp.maximum(sq_norm, _const(0.0, phys_dtype))
    lr_sq = jnp.asarray(lr, dtype=phys_dtype) ** 2
    tr_scale = jnp.minimum(
        _const(1.0, phys_dtype),
        jnp.sqrt(_const(norm_constraint, phys_dtype) / (lr_sq * sq_norm + eps)),
    )
    dp = jax.tree_util.tree_map(lambda d: (d * tr_scale).astype(phys_dtype), dp)
    new_state = {
        "vel": kfac_state["vel"],
        "A": A_new,
        "G": G_new,
        "F_diag": F_new,
        "step": step + jnp.int32(1),
    }
    return dp, new_state, tr_scale, sq_norm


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


def _resolve_mcmc_proposal(proposal, atoms, charges=None, aniso_z_thresh=1.5, aniso_rc=None):
    """Resolve MCMC proposal mode and heavy-atom geometry parameters.

    Returns ``(resolved_mode, heavy_atoms_np_or_None, rc_float_or_None, z_max_float)``.
    ``proposal="auto"`` activates ``core_valence_aniso`` on multi-shell all-electron
    systems (``Z_max >= 2.5``, e.g. Li, Be, C, Si) and stays ``isotropic`` on HEG / H.
    """
    if proposal not in MCMC_PROPOSALS:
        raise ValueError(f"mcmc_proposal must be one of {MCMC_PROPOSALS}, got {proposal!r}")
    if atoms is None:
        return "isotropic", None, None, 0.0

    atoms_np = np.asarray(atoms, dtype=np.float64)
    z_np = (np.ones((atoms_np.shape[0],), dtype=np.float64)
            if charges is None else np.asarray(charges, dtype=np.float64).reshape(-1))
    z_max = float(np.max(z_np)) if z_np.size > 0 else 0.0

    if proposal == "auto":
        resolved = "core_valence_aniso" if z_max >= 2.5 else "isotropic"
    else:
        resolved = proposal

    if resolved == "isotropic":
        return "isotropic", None, None, z_max

    heavy_mask = z_np >= float(aniso_z_thresh)
    if np.any(heavy_mask):
        heavy_atoms = atoms_np[heavy_mask]
        z_heavy_mean = float(np.mean(z_np[heavy_mask]))
    else:
        heavy_atoms = atoms_np
        z_heavy_mean = max(float(np.mean(z_np)), 1.0)
    rc_val = (2.25 / z_heavy_mean) if aniso_rc is None else float(aniso_rc)
    if rc_val <= 0.0:
        raise ValueError(f"aniso_rc must be positive, got {rc_val!r}")
    return "core_valence_aniso", heavy_atoms, rc_val, z_max


def _check_coupling_guard(atoms, charges, optimizer, resolved_proposal,
                          spring_epochs=1, n_chunks=1, coupling_guard=True):
    """Warn on known destructive sampler-optimizer coupling mismatches on heavy-atom solids."""
    if not coupling_guard or atoms is None:
        return
    atoms_np = np.asarray(atoms, dtype=np.float64)
    z_np = (np.ones((atoms_np.shape[0],), dtype=np.float64)
            if charges is None else np.asarray(charges, dtype=np.float64).reshape(-1))
    z_max = float(np.max(z_np)) if z_np.size > 0 else 0.0
    if z_max < 2.5:
        return

    if optimizer in ("minsr", "streaming_cgsr") and resolved_proposal == "isotropic":
        warnings.warn(
            f"Uncoupled heavy-atom VMC configuration detected (Z_max={z_max:.1f}): "
            f"exact natural gradient ({optimizer!r}) paired with 'isotropic' MCMC amplifies "
            f"core-valence walker-lag bias because core electrons lock step size while "
            f"high-fidelity SR updates outpace valence relaxation. Use "
            f"mcmc_proposal='core_valence_aniso' or 'auto' (or make_coupled_vmc_step), "
            f"or pass coupling_guard=False to silence intentionally.",
            RuntimeWarning,
            stacklevel=3,
        )
    elif optimizer == "streaming_spring" and int(spring_epochs) == 1 and int(n_chunks) > 1:
        warnings.warn(
            f"Single-epoch streaming_spring across {int(n_chunks)} micro-batches on a "
            f"heavy-atom system (Z_max={z_max:.1f}) introduces Block-Kaczmarz non-commutativity "
            f"spectral distortion and negative top-mode transfer. Set spring_epochs>=3 with "
            f"spring_shuffle=True, or switch to minsr/streaming_cgsr coupled with "
            f"mcmc_proposal='core_valence_aniso' (or make_coupled_vmc_step).",
            RuntimeWarning,
            stacklevel=3,
        )


def make_mcmc_fn(log_psi_single_twist, L, n_walkers, mcmc_steps, dtype=REAL, micro_batch=None,
                 proposal="isotropic", atoms=None, charges=None,
                 aniso_ratio=3.2, aniso_rc=None, aniso_z_thresh=1.5,
                 adapt_step_size=True, adapt_factor=1.02):
    """Micro-batched Metropolis-Hastings MCMC kernel supporting arbitrary 3x3 lattice L.

    Supports ``proposal="isotropic"`` (standard uniform Gaussian all-electron moves),
    ``proposal="core_valence_aniso"`` (distance-conditioned state-dependent Gaussian width
    ``sigma_i(r_i) = ss * [1 + (aniso_ratio - 1) * tanh((d_heavy(r_i) / r_c)^2)]`` with
    exact Metropolis-Hastings reverse-proposal log-ratio preserving detailed balance),
    and ``proposal="auto"`` (activates ``core_valence_aniso`` automatically when
    ``atoms`` contains heavy nuclei with ``Z >= 2.5``).
    """
    dt = jnp.dtype(dtype)
    L_mat, L_inv, L_inv_T, _, _ = _lattice_tensors(L, dt)
    resolved_prop, heavy_atoms_np, rc_val, _ = _resolve_mcmc_proposal(
        proposal, atoms, charges=charges, aniso_z_thresh=aniso_z_thresh, aniso_rc=aniso_rc
    )
    use_aniso = (resolved_prop == "core_valence_aniso") and (float(aniso_ratio) != 1.0)
    if float(aniso_ratio) < 1.0:
        raise ValueError(f"aniso_ratio must be >= 1.0, got {aniso_ratio!r}")
    if float(adapt_factor) <= 1.0:
        raise ValueError(f"adapt_factor must be > 1.0, got {adapt_factor!r}")
    af = float(adapt_factor)
    af_up = _const(af, dt)
    af_dn = _const(0.98 if abs(af - 1.02) < 1e-12 else (1.0 / af), dt)
    if use_aniso:
        heavy_atoms_d = jnp.asarray(heavy_atoms_np, dtype=dt)
        ratio_m1 = _const(float(aniso_ratio) - 1.0, dt)
        inv_rc_sq = _const(1.0 / (rc_val * rc_val), dt)
        # Shortest perpendicular distance between parallel Bravais lattice planes
        h_min = float(1.0 / np.max(np.linalg.norm(np.asarray(L_inv, dtype=np.float64), axis=-1)))
        ss_max_aniso = _const(max(1e-3, 0.25 * h_min / float(aniso_ratio)), dt)
        ss_min_aniso = _const(1e-4, dt)

        def _sigma_per_electron(r_batch, ss_val):
            dr = r_batch[:, :, None, :] - heavy_atoms_d[None, None, :, :]
            s = dr @ L_inv_T
            s = s - jnp.round(s)
            d_cart = s @ L_mat.T
            d_sq_min = jnp.min(jnp.sum(d_cart ** 2, axis=-1), axis=-1)
            return ss_val * (_const(1.0, dt) + ratio_m1 * jnp.tanh(d_sq_min * inv_rc_sq))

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
            z = jax.random.normal(k1, r_c.shape, dtype=dt)
            if use_aniso:
                sig_c = _sigma_per_electron(r_c, ss)
                delta = sig_c[:, :, None] * z
                prop = wrap_positions(r_c + delta, L_mat)
                sig_p = _sigma_per_electron(prop, ss)
                delta_sq = jnp.sum(delta ** 2, axis=-1)
                z_sq = jnp.sum(z ** 2, axis=-1)
                # Exact MH Hastings log-ratio: log q(r_c | prop) - log q(prop | r_c)
                log_q_ratio = jnp.sum(
                    _const(-3.0, dt) * jnp.log(sig_p / sig_c)
                    - _const(0.5, dt) * delta_sq / (sig_p ** 2)
                    + _const(0.5, dt) * z_sq,
                    axis=-1,
                )
                lp_p = eval_lp_batch(prop)
                log_alpha = (lp_p - lp_c) + log_q_ratio
            else:
                prop = wrap_positions(r_c + ss * z, L_mat)
                lp_p = eval_lp_batch(prop)
                log_alpha = lp_p - lp_c
            acc = jnp.log(jax.random.uniform(k2, (n_walkers,), dtype=dt)) < log_alpha
            return (jnp.where(acc[:, None, None], prop, r_c), jnp.where(acc, lp_p, lp_c), k_c), jnp.mean(acc)

        lp0 = eval_lp_batch(r_w)
        (r_out, _, _), accs = lax.scan(one_mcmc, (r_w, lp0, k_tw), None, length=mcmc_steps)
        mean_acc = jnp.mean(accs)
        if adapt_step_size:
            ss_next = jnp.where(mean_acc > 0.55, ss * af_up, jnp.where(mean_acc < 0.45, ss * af_dn, ss))
            if use_aniso:
                ss_next = jnp.clip(ss_next, ss_min_aniso, ss_max_aniso)
        else:
            ss_next = ss
        return r_out, ss_next, mean_acc

    return mcmc_twist


# =============================================================================
# 5. System Builders: 3D HEG, 1D H-Chain, General Crystal & Rock-Salt LiH
# =============================================================================

def make_heg_spec(n_e, n_walkers, n_twists=1, seed=101, dtype="float64",
                  d1=24, d2=12, n_det=4, mcmc_steps=6, twists=None, r_s=2.0,
                  n_real=None, n_rec=None, n_layers=2, spin_split=False):
    if n_e % 2 != 0:
        raise ValueError("n_e must be even for a closed-shell HEG")
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    n_up = n_e // 2
    L_val = ((4.0 * math.pi * n_e / 3.0) ** (1.0 / 3.0)) * r_s
    L_d = np.array([L_val, L_val, L_val], dtype=np.float64)
    if twists is None:
        n_tw = int(n_twists)
        if n_tw < 1:
            raise ValueError(f"n_twists must be >= 1, got {n_twists!r}")
        if n_tw == 1:
            twists = np.array([[0.13, 0.21, 0.07]], dtype=np.float64)
        else:
            rng_tw = np.random.default_rng(int(seed) + 777)
            twists = rng_tw.uniform(-0.5, 0.5, size=(n_tw, 3))
            twists[0] = [0.13, 0.21, 0.07]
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
                     L_perp=12.0, n_real=None, n_rec=None, n_layers=2, spin_split=False):
    if n_e % 2 != 0:
        raise ValueError("n_e must be even for closed-shell H-chain")
    mode_name, trunk_dt, phys_dt = resolve_dtypes(dtype)
    n_up = n_e // 2
    L_d = np.array([n_e * spacing, L_perp, L_perp], dtype=np.float64)
    atoms = jnp.array([[i * spacing, 0.0, 0.0] for i in range(n_e)], dtype=phys_dt)
    if twists is None:
        n_tw = int(n_twists)
        if n_tw < 1:
            raise ValueError(f"n_twists must be >= 1, got {n_twists!r}")
        if n_tw == 1:
            twists = np.array([[0.17, 0.0, 0.0]], dtype=np.float64)
        else:
            kx = (np.arange(n_tw, dtype=np.float64) + 0.5) / n_tw - 0.5
            twists = np.stack([kx, np.zeros(n_tw, dtype=np.float64), np.zeros(n_tw, dtype=np.float64)], axis=-1)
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

        def el_one(pp, rr, kv):
            r_p = rr.astype(pdt)
            ee_base_p = _periodic_metric_base_ee_sym(r_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p)
            ke = analytical_ke(
                pp, r_p, kv, kv, L_p, n_up, atoms=None, charges=None,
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

    def el_one(pp, rr, kv):
        r_p = rr.astype(pdt)
        ee_base_p = _periodic_metric_base_ee_sym(r_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p)
        dr_en_p = r_p[:, None, :] - atoms_p[None, :, :]
        en_base_p = _periodic_metric_base(dr_en_p, L_inv_p, L_inv_T_p, M_p, MG_p, G_diag_p)
        ke = analytical_ke(
            pp, r_p, kv, kv, L_p, n_up, atoms=atoms_p, charges=charges,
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
    """Batched (local energy, log psi, (grad_re, grad_im)) for equivalence & precision gates."""
    n_up = int(spec["n_up"])
    L = _spec_lattice(spec)
    atoms, charges = spec["atoms"], spec.get("charges")
    tdt, pdt = _spec_dtypes(spec)

    el_one = _make_fused_local_energy_fn(
        spec, coord_block_size=coord_block_size, scan_dets=scan_dets,
        bloch_strategy=bloch_strategy,
    )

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
    def operator_step(params, r_batch, kv_batch):
        n_w = r_batch.shape[0]
        mb = min(m, n_w)
        if n_w % mb != 0:
            raise ValueError(f"micro_batch={mb} must divide n_walkers={n_w}")
        n_chunks = n_w // mb
        r_chunks = r_batch.reshape(n_chunks, mb, r_batch.shape[1], 3)
        k_chunks = kv_batch.reshape(n_chunks, mb, kv_batch.shape[1], 3)

        _, el_chunks = lax.scan(
            lambda _, inp: (None, jax.vmap(el_one_fused, in_axes=(None, 0, 0))(params, inp[0], inp[1])),
            None, (r_chunks, k_chunks),
        )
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
    """Jitted full VMC step supporting ``minsr``, ``streaming_kfac``, ``streaming_spring``, and ``streaming_cgsr``.

    - ``minsr``            : Exact full sample-space realified complex MinSR using a pre-centered
                             single-buffer 1x-O layout (supports float64/float32 Jacobian,
                             ``isotropic`` [default, unbiased], ``adaptive`` [unbiased trace-scaled],
                             or legacy ``lm`` [sample-diagonal, biased] damping, exact full-batch
                             projected SPRING momentum via ``minsr_spring_mu in [0, 1)``, and
                             optional Gram-only precision override ``minsr_gram_precision`` e.g.
                             ``"default"``/``"tf32"`` under global IEEE).
    - ``streaming_kfac``   : Dual-pass micro-batched realified Fubini-Study KFAC
                             (O(1) optimizer VRAM in n_walkers; per-twist centering; lr^2 trust region).
    - ``streaming_spring`` : Dual Block-Kaczmarz streaming SPRING (O(m * P) block Jacobian
                             and O(N_w) dual state with exact Pass-2A global mean centering;
                             preserves exact Tikhonov damping across ``spring_epochs >= 1`` sweeps).
    - ``streaming_cgsr``   : Matrix-free micro-batched JVP/VJP Conjugate-Gradient SR
                             (O(P) optimizer state, O(m * acts) workspace, micro-batch-invariant exact SR,
                             with exact orthogonal projected momentum when ``cg_mu in (0, 1)``).
    - ``mcmc_proposal``    : ``"isotropic"`` (legacy default), ``"core_valence_aniso"`` (exact
                             detailed-balance core-valence distance-conditioned MH), or ``"auto"``.
    - ``clip_mode``        : ``"l2"`` (legacy Euclidean norm cap ``max_update_norm=0.80``) or
                             ``"fubini_study"`` (exact Fubini-Study trust region constraining
                             ``|lr| * ||dp||_FS <= fs_norm_constraint`` with generous L2 safety cap).
    - ``coupling_guard``   : Emits a RuntimeWarning when exact SR is paired with isotropic MCMC
                             (or single-epoch multi-chunk SPRING) on heavy-atom systems (Z >= 2.5).
    - ``donate_carry``     : When True, compiles with ``donate_argnums=(0,)`` so XLA reuses input carry
                             buffers (params, optimizer state, walkers) in place to cut steady-state GPU HBM.
    """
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
    kvecs_arr = spec["kvecs_arr"]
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
            p, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
            trunk_dtype=tdt, phys_dtype=pdt,
        ),
        L, n_walkers, int(spec["mcmc_steps"]), dtype=pdt, micro_batch=micro_batch,
        proposal=mcmc_proposal, atoms=atoms, charges=charges,
        aniso_ratio=mcmc_aniso_ratio, aniso_rc=mcmc_aniso_rc,
        aniso_z_thresh=mcmc_aniso_z_thresh,
    )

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

    el_one_fused = _make_fused_local_energy_fn(
        spec, coord_block_size=coord_block_size, scan_dets=scan_dets,
        bloch_strategy=bloch_strategy,
    )

    def _el_chunk(pp, rc, kc):
        return jax.vmap(el_one_fused, in_axes=(None, 0, 0))(pp, rc, kc)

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
            w_all, kvecs_arr, ss_all, jax.random.split(k_mc, n_twists)
        )
        acc_mean = jnp.mean(acc_tw)
        ss_mean = jnp.mean(ss_all)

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
            p_flat_ref, unflatten_p = ravel_pytree(p)
            n_params_flat = p_flat_ref.shape[0]

            # Pass 2A: exact per-twist mean Re/Im gradients via scalar-sum VJP in O(P) memory.
            # Enables single-buffer 1x-O construction with zero post-scan centering/concat copies.
            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw
            inv_nwalkers = _const(1.0 / n_walkers, pdt)

            def mean_grad_tw(_, inp_tw):
                r_tw, kv_tw = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)

                def eval_sum_mb(q, r_mb):
                    lps = jax.vmap(
                        lambda rr: ref_log_psi_complex(
                            q, rr, kv_tw, kv_tw, L, n_up, atoms=atoms, charges=charges,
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

            _, (mu_re_tw, mu_im_tw) = lax.scan(mean_grad_tw, None, (w_all, kvecs_arr))

            # Pass 2B: build single pre-centered interleaved Jacobian buffer O_chunks: (n_chunks, 2*m, P) in jdt.
            # Centering in pdt before casting to jdt avoids float32 catastrophic cancellation.
            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
            tw_chunks = tw_idx_flat.reshape(n_chunks, m)

            def grad_chunk_centered(_, inp):
                rc, kc, tc = inp
                g_re, g_im = jax.vmap(
                    lambda rr, kv: _log_psi_re_im_grads_single(p, rr, kv, L, n_up, atoms, tdt, pdt, charges=charges)
                )(rc, kc)
                u_re = (_flatten_batch_tree(g_re).astype(pdt) - mu_re_tw[tc]).astype(jdt)
                u_im = (_flatten_batch_tree(g_im).astype(pdt) - mu_im_tw[tc]).astype(jdt)
                return None, jnp.concatenate([u_re, u_im], axis=0)

            _, O_chunks = lax.scan(grad_chunk_centered, None, (r_chunks, k_chunks, tw_chunks))
            O = O_chunks.reshape(2 * n_w, n_params_flat)                # Single 1x-O view in jdt

            # Interleaved rhs matching O row order (MinSR is strictly row-permutation invariant)
            d_chunks = d_flat.reshape(n_chunks, m)
            rhs = jnp.concatenate([
                _const(2.0, pdt) * jnp.real(d_chunks),
                _const(2.0, pdt) * jnp.imag(d_chunks),
            ], axis=1).reshape(2 * n_w)

            # Gram matrix via transpose-free dot_general (optionally using minsr_gram_precision)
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
                # Exact Full-Batch SPRING (orthogonal projected momentum onto null-space of current O):
                # dp = mu*dp_prev + (1/N_w) O^T (T + reg)^{-1} (rhs - O (mu*dp_prev))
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
                # Exact O(N_w^2) Fubini-Study norm: dp^T S dp = (1/N_w) ||T_mat v_coeff||_2^2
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
            # Per-twist centering in O(1) memory w.r.t. both n_walkers and n_twists
            mb_tw = min(m, n_walkers)
            while n_walkers % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_walkers // mb_tw
            inv_nwalkers = _const(1.0 / n_walkers, pdt)
            inv_ntw = _const(1.0 / n_twists, pdt)

            def kfac_twist(tw_acc, inp_tw):
                g_tw_acc, A_tw_acc, G_tw_acc, F_tw_acc = tw_acc
                r_tw, kv_tw, d_tw_i = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)
                dc_tw = d_tw_i.reshape(n_loc_c, mb_tw)
                kc_mb = jnp.broadcast_to(kv_tw[None, :, :], (mb_tw, kv_tw.shape[0], 3))

                def kfac_chunk(acc, inp):
                    g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc = acc
                    rc, dc = inp
                    gv, gr, gi, fsq, Aw, Gw, gzrw, gziw = jax.vmap(
                        lambda rr, kv, de: _kfac_single_walker_stats(
                            p, rr, kv, de, L, n_e, n_up, atoms, charges, tdt, pdt
                        )
                    )(rc, kc_mb, dc)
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
                            # Orbital heads: (n_det, n_sig) -> (n_det, n_sig, n_sig)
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
                kfac_twist, init_tw_acc, (w_all, kvecs_arr, d_tw)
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
            # Exact Matrix-Free Conjugate-Gradient SR via micro-batched Pass-2 JVP/VJP:
            # O(P) state, O(m * activations) transient workspace, ZERO O(2*N_w*P) or O(m*P) Jacobian!
            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
            tw_chunks = tw_idx_flat.reshape(n_chunks, m)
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

                    _, f_lin = jax.linearize(f_mb, p)
                    q_re, q_im = f_lin(v_tree)
                    qt_re = q_re - mu_re_dot_v[twc]
                    qt_im = q_im - mu_im_dot_v[twc]
                    (g_mb,) = jax.linear_transpose(f_lin, p)((qt_re, qt_im))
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

            # Conjugate Gradient solver with exact SPRING orthogonal projected momentum when cg_mu > 0:
            # (S + lam I) dp = rhs_g + lam * x0  <=>  dp = x0 + (S + lam I)^{-1} (rhs_g - S x0)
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
            # Exact zero-extra-matvec Fubini-Study norm via CG residual identity:
            # (S + lam I) dp = b_rhs - r_final => dp^T S dp = dp^T (b_rhs - r_final) - lam ||dp||^2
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
            # Pass 2A: exact per-twist mean Re/Im gradients in O(P) memory (scalar sum grad!)
            tw_idx_flat = jnp.repeat(jnp.arange(n_twists), n_walkers)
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

            # Pass 2B: Dual Block-Kaczmarz SPRING (O(2*m*P) Jacobian + O(N_w) dual state;
            # preserves exact isotropic Tikhonov damping lam_sp across multi-epoch sweeps)
            prev_dp_flat, unflatten = ravel_pytree(opt_state["vel"])
            dp_init = _const(spring_mu, pdt) * prev_dp_flat.astype(pdt)
            lam_sp = _const(spring_damping, pdt)
            relax_sp = _const(spring_relax, pdt)
            eye_2m = jnp.eye(2 * m, dtype=pdt)
            all_idx = jnp.arange(n_w)

            def spring_block_body(carry_sp, inp):
                dp_cur, v_re, v_im = carry_sp
                rc, kc, dc, twc, idx_c = inp
                g_re, g_im = jax.vmap(
                    lambda rr, kv: _log_psi_re_im_grads_single(p, rr, kv, L, n_up, atoms, tdt, pdt, charges=charges)
                )(rc, kc)
                u_re = _flatten_batch_tree(g_re).astype(pdt) - mu_re_tw[twc]
                u_im = _flatten_batch_tree(g_im).astype(pdt) - mu_im_tw[twc]
                O_blk = jnp.concatenate([u_re, u_im], axis=0)           # (2*m, P)
                rhs_blk = jnp.concatenate([_const(2.0, pdt) * jnp.real(dc),
                                           _const(2.0, pdt) * jnp.imag(dc)], axis=0)
                v_blk = jnp.concatenate([v_re[idx_c], v_im[idx_c]], axis=0)
                # Dual Block-Kaczmarz update maintaining dp_cur = dp_init + (1/N_w) O^T v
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
                    k_sp = k_flat[perm].reshape(n_chunks, m, kvecs_arr.shape[1], 3)
                    d_sp = d_flat[perm].reshape(n_chunks, m)
                    tw_sp = tw_idx_flat[perm].reshape(n_chunks, m)
                    idx_sp = perm.reshape(n_chunks, m)
                else:
                    r_sp = r_chunks
                    k_sp = k_chunks
                    d_sp = d_flat.reshape(n_chunks, m)
                    tw_sp = tw_idx_flat.reshape(n_chunks, m)
                    idx_sp = all_idx.reshape(n_chunks, m)
                (dp_flat, _, _), _ = lax.scan(spring_block_body, init_sp, (r_sp, k_sp, d_sp, tw_sp, idx_sp))
            else:
                # Multi-epoch randomized Dual Block-Kaczmarz sweeps converging to exact isotropic SPRING
                epoch_keys = jax.random.split(k_shuf, int(spring_epochs))
                d_chunks_sp = d_flat.reshape(n_chunks, m)
                tw_chunks_sp = tw_idx_flat.reshape(n_chunks, m)
                idx_chunks_sp = all_idx.reshape(n_chunks, m)

                def spring_epoch_body(sp_ep, k_ep):
                    if spring_shuffle:
                        perm = jax.random.permutation(k_ep, n_w)
                        r_ep = r_flat[perm].reshape(n_chunks, m, n_e, 3)
                        k_ep_c = k_flat[perm].reshape(n_chunks, m, kvecs_arr.shape[1], 3)
                        d_ep = d_flat[perm].reshape(n_chunks, m)
                        tw_ep = tw_idx_flat[perm].reshape(n_chunks, m)
                        idx_ep = perm.reshape(n_chunks, m)
                    else:
                        r_ep = r_chunks
                        k_ep_c = k_chunks
                        d_ep = d_chunks_sp
                        tw_ep = tw_chunks_sp
                        idx_ep = idx_chunks_sp
                    sp_out, _ = lax.scan(spring_block_body, sp_ep, (r_ep, k_ep_c, d_ep, tw_ep, idx_ep))
                    return sp_out, None

                (dp_flat, _, _), _ = lax.scan(spring_epoch_body, init_sp, epoch_keys)

            if clip_mode == "fubini_study" or return_metrics:
                dp_tree_tmp = unflatten(dp_flat)
                mu_re_dot_dp = mu_re_tw @ dp_flat
                mu_im_dot_dp = mu_im_tw @ dp_flat
                tw_chunks_fs = tw_idx_flat.reshape(n_chunks, m)

                def fs_jvp_chunk(acc, inp):
                    rc, kc, twc = inp

                    def f_mb(q):
                        lps = jax.vmap(
                            lambda rr, kv: ref_log_psi_complex(
                                q, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
                                trunk_dtype=tdt, phys_dtype=pdt,
                            )
                        )(rc, kc)
                        return jnp.real(lps).astype(pdt), jnp.imag(lps).astype(pdt)

                    _, (q_re, q_im) = jax.jvp(f_mb, (p,), (dp_tree_tmp,))
                    qt_re = q_re - mu_re_dot_dp[twc]
                    qt_im = q_im - mu_im_dot_dp[twc]
                    return acc + jnp.sum(qt_re ** 2 + qt_im ** 2), None

                fs_sum_sq, _ = lax.scan(fs_jvp_chunk, _const(0.0, pdt), (r_chunks, k_chunks, tw_chunks_fs))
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
    kvecs_arr = spec["kvecs_arr"]
    tdt, pdt = _spec_dtypes(spec)

    log_psi_fn = lambda p, rr, kv: ref_log_psi_complex(
        p, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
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
                w_all, kvecs_arr, ss, jax.random.split(rng_k, n_twists)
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
                w_c, kvecs_arr, ss_c, jax.random.split(k_step, n_twists)
            )
            return (w_n, ss_n, k_c), jnp.mean(acc_n)

        (w_out, ss_out, k_out), accs = lax.scan(one_round, (w_all, ss0, rng_k), None, length=n_rounds)
        mean_acc = jnp.mean(accs)
        if mcmc_rem is not None:
            w_out, ss_out, acc_r = jax.vmap(lambda rw, kv, s, kk: mcmc_rem(params, rw, kv, s, kk))(
                w_out, kvecs_arr, ss_out, jax.random.split(k_out, n_twists)
            )
            mean_acc = (mean_acc * _const(float(n_rounds * chunk_st), pdt)
                        + jnp.mean(acc_r) * _const(float(rem_st), pdt)) / _const(float(burnin_steps), pdt)
        if return_step_size:
            return w_out, ss_out, mean_acc
        return w_out, mean_acc

    return burnin_adaptive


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
    """Exact data-parallel multi-GPU VMC step supporting ``minsr``, ``streaming_kfac``, and ``streaming_cgsr``.

    Supports single-buffer pre-centered 1x-O MinSR, ``minsr_jac_dtype`` (``float64``/``float32``),
    ``minsr_damping_mode`` (``isotropic`` [default, unbiased] / ``adaptive`` / legacy ``lm``),
    ``minsr_spring_mu`` exact projected momentum, ``minsr_gram_precision`` Gram-only matmul precision
    override, per-twist centered ``streaming_kfac`` with ``lr^2`` trust region, and matrix-free
    ``streaming_cgsr`` with exact SPRING orthogonal projected momentum.
    When ``donate_carry=True``, compiles with ``donate_argnums=(0,)`` so XLA reuses sharded carry
    buffers in place across steps.
    """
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
            w_loc, kvecs_arr, ss_all, jax.random.split(k_mc, n_twists)
        )
        mean_acc = lax.pmean(acc_loc, "dev") if n_dev > 1 else acc_loc
        ss_next = jnp.where(mean_acc > 0.55, ss_all * 1.02, jnp.where(mean_acc < 0.45, ss_all * 0.98, ss_all))
        if use_aniso_clamp:
            ss_next = jnp.clip(ss_next, ss_min_sh, ss_max_sh)

        r_flat = w_loc.reshape(n_loc_total, n_e, 3)
        k_flat = jnp.repeat(kvecs_arr, n_loc_per_tw, axis=0)
        r_chunks = r_flat.reshape(n_chunks, m, n_e, 3)
        k_chunks = k_flat.reshape(n_chunks, m, kvecs_arr.shape[1], 3)

        def el_chunk(pp, rc, kc):
            return jax.vmap(el_one_fused, in_axes=(None, 0, 0))(pp, rc, kc)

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

            # Pass 2A: exact per-twist global mean Re/Im gradients via scalar-sum VJP + pmean in O(P) memory
            mb_tw = min(m, n_loc_per_tw)
            while n_loc_per_tw % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_loc_per_tw // mb_tw
            inv_loc_w = _const(1.0 / n_loc_per_tw, pdt)

            def mean_grad_tw_loc(_, inp_tw):
                r_tw, kv_tw = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)

                def eval_sum_mb(q, r_mb):
                    lps = jax.vmap(
                        lambda rr: ref_log_psi_complex(
                            q, rr, kv_tw, kv_tw, L, n_up, atoms=atoms, charges=charges,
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

            _, (mu_re_tw, mu_im_tw) = lax.scan(mean_grad_tw_loc, None, (w_loc, kvecs_arr))
            if n_dev > 1:
                mu_re_tw = lax.pmean(mu_re_tw, "dev")
                mu_im_tw = lax.pmean(mu_im_tw, "dev")

            # Pass 2B: single pre-centered interleaved local Jacobian buffer U_loc: (B_loc, P) in jdt
            tw_idx_loc = jnp.repeat(jnp.arange(n_twists), n_loc_per_tw)
            tw_chunks_loc = tw_idx_loc.reshape(n_chunks, m)

            def grad_chunk_loc(_, inp):
                rc, kc, tc = inp
                g_re, g_im = jax.vmap(
                    lambda rr, kv: _log_psi_re_im_grads_single(p, rr, kv, L, n_up, atoms, tdt, pdt, charges=charges)
                )(rc, kc)
                u_re = (_flatten_batch_tree(g_re).astype(pdt) - mu_re_tw[tc]).astype(jdt)
                u_im = (_flatten_batch_tree(g_im).astype(pdt) - mu_im_tw[tc]).astype(jdt)
                return None, jnp.concatenate([u_re, u_im], axis=0)

            _, U_chunks = lax.scan(grad_chunk_loc, None, (r_chunks, k_chunks, tw_chunks_loc))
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
            # Exact sharded matrix-free CG-SR with SPRING projected momentum (O(P) state)
            tw_idx_loc = jnp.repeat(jnp.arange(n_twists), n_loc_per_tw)
            tw_chunks_loc = tw_idx_loc.reshape(n_chunks, m)
            p_flat_ref, unflatten = ravel_pytree(p)

            mb_tw = min(m, n_loc_per_tw)
            while n_loc_per_tw % mb_tw != 0:
                mb_tw -= 1
            n_loc_c = n_loc_per_tw // mb_tw
            inv_loc_w = _const(1.0 / n_loc_per_tw, pdt)

            def mean_and_var_tw_loc(inp_tw):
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
                mean_and_var_tw_loc, (w_loc, kvecs_arr, d_loc)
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
                    rc, kc, twc = inp

                    def f_mb(q):
                        lps = jax.vmap(
                            lambda rr, kv: ref_log_psi_complex(
                                q, rr, kv, kv, L, n_up, atoms=atoms, charges=charges,
                                trunk_dtype=tdt, phys_dtype=pdt,
                            )
                        )(rc, kc)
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
                    mv_chunk, (z_tree, z_tw, z_tw), (r_chunks, k_chunks, tw_chunks_loc)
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
                r_tw, kv_tw, d_tw_i = inp_tw
                rc_tw = r_tw.reshape(n_loc_c, mb_tw, n_e, 3)
                dc_tw = d_tw_i.reshape(n_loc_c, mb_tw)
                kc_mb = jnp.broadcast_to(kv_tw[None, :, :], (mb_tw, kv_tw.shape[0], 3))

                def kfac_chunk(acc, inp):
                    g_acc, gr_acc, gi_acc, f_acc, A_acc, G_acc, gzr_acc, gzi_acc = acc
                    rc, dc = inp
                    gv, gr, gi, fsq, Aw, Gw, gzr_w, gzi_w = jax.vmap(
                        lambda rr, kv, de: _kfac_single_walker_stats(
                            p, rr, kv, de, L, n_e, n_up, atoms, charges, tdt, pdt
                        )
                    )(rc, kc_mb, dc)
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
                kfac_twist_loc, init_tw_acc, (w_loc, kvecs_arr, d_loc)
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


def recommend_coupled_config(spec, n_devices=1, memory_budget_gb=None, prefer_exact=True,
                             regime="production", fs_norm_per_electron=0.15, spring_mu=0.85,
                             clamp_to_device_limit=True):
    """Jointly recommend sampler, natural-gradient optimizer, trust region, and burn-in parameters.

    Prevents the non-additive heavy-atom sampler-optimizer feedback loop by coupling:
    1. Exact detailed-balance ``core_valence_aniso`` MCMC on multi-shell all-electron systems
       (``Z_max >= 2.5``) with charge-adaptive cutoff ``r_c = 2.25 / Z_heavy_mean`` and ``gamma = 3.2``.
    2. Spectrally faithful natural-gradient preconditioning with exact orthogonal projected
       momentum (Full-Batch SPRING ``minsr`` with ``minsr_damping_mode='isotropic'`` and
       ``minsr_spring_mu=0.85`` in float64 or float32 single-buffer 1x-O Jacobian tier when within
       effective device memory budget, or matrix-free ``streaming_cgsr`` with ``cg_mu=0.85`` beyond
       budget; or multi-epoch randomized ``streaming_spring`` on single device / centered
       ``streaming_kfac`` on multi-device when ``prefer_exact=False``).
    3. Exact Fubini-Study quantum-fidelity trust-region scaling (``clip_mode="fubini_study"``) and
       zero unprojected heavy-ball overshoot (``momentum_beta=0.0``):
       - ``regime="production"`` (default): global fidelity cap ``delta_FS = 0.08``
         (``F >= cos^2(0.08) = 99.36%/step``) paired with ``recommended_lr = 0.056 / sqrt(N_e)``,
         preventing finite-sweep MCMC walker lag and clipping saturation near the ground state.
       - ``regime="cold_start"``: size-consistent early-descent cap
         ``delta_FS = fs_norm_per_electron * sqrt(N_e)`` paired with ``recommended_lr = 0.10``
         for rapid descent from random initialization.
    """
    if regime not in ("production", "cold_start"):
        raise ValueError(f"regime must be 'production' or 'cold_start', got {regime!r}")

    n_e = int(spec["n_e"])
    n_twists, n_walkers = int(spec["n_twists"]), int(spec["n_walkers"])
    n_w = n_twists * n_walkers
    n_params = int(count_params(spec["params"]))
    atoms, charges = spec["atoms"], spec.get("charges")
    resolved_prop, _, rc_val, z_max = _resolve_mcmc_proposal("auto", atoms, charges=charges)
    is_heavy = (resolved_prop == "core_valence_aniso")

    sqrt_ne = math.sqrt(float(max(1, n_e)))
    fs_norm_production = 0.08
    fs_norm_cold = round(float(fs_norm_per_electron) * sqrt_ne, 4)
    lr_production = round(0.056 / sqrt_ne, 4)
    lr_cold = 0.10
    if regime == "cold_start":
        fs_norm_constraint = fs_norm_cold
        recommended_lr = lr_cold
    else:
        fs_norm_constraint = fs_norm_production
        recommended_lr = lr_production
    mu_val = float(spring_mu)

    if is_heavy:
        z_np = (np.ones((np.asarray(atoms).shape[0],), dtype=np.float64)
                if charges is None else np.asarray(charges, dtype=np.float64).reshape(-1))
        heavy_mask = z_np >= 1.5
        z_heavy_mean = float(np.mean(z_np[heavy_mask])) if np.any(heavy_mask) else max(z_max, 1.0)
        mcmc_aniso_ratio = 3.2
        mcmc_aniso_rc = float(rc_val)
        init_step_size = float(min(0.15, 0.20 / z_heavy_mean))
        burnin_steps = max(250, 20 * int(spec["mcmc_steps"]))
        burnin_adapt_every = 5
        burnin_adapt_factor = 1.08
    else:
        mcmc_aniso_ratio = 1.0
        mcmc_aniso_rc = None
        init_step_size = 0.40
        burnin_steps = max(20, 2 * int(spec["mcmc_steps"]))
        burnin_adapt_every = 5
        burnin_adapt_factor = 1.04

    n_dev = max(1, int(n_devices))
    device_limit_gb = _detect_device_memory_limit_gb()
    if memory_budget_gb is None:
        budget_gb = float(device_limit_gb) if device_limit_gb is not None else 4.0
    else:
        budget_gb = float(memory_budget_gb)
        if clamp_to_device_limit and device_limit_gb is not None:
            budget_gb = min(budget_gb, float(device_limit_gb))
    budget_bytes = budget_gb * (1024.0 ** 3) * n_dev
    jac_bytes_f64 = 2 * n_w * n_params * 8
    jac_bytes_f32 = 2 * n_w * n_params * 4
    n_loc_total = (n_twists * (n_walkers // n_dev)) if (n_dev > 1 and n_walkers % n_dev == 0) else n_w
    micro_batch = _choose_exact_divisor(n_loc_total, min(16, n_loc_total), min_b=1, max_b=min(32, n_loc_total))

    opt_specific = {}
    if prefer_exact:
        # Single-buffer pre-centered MinSR uses ~1.05x O static temp (+ small Gram/workspace)
        if n_w <= 512 and jac_bytes_f64 <= 0.30 * budget_bytes:
            optimizer = "minsr"
            opt_specific = {
                "minsr_jac_dtype": None,
                "minsr_damping_mode": "isotropic",
                "minsr_iso_damping": 1e-3,
                "minsr_spring_mu": mu_val,
                "minsr_gram_precision": None,
            }
        elif n_w <= 2048 and jac_bytes_f32 <= 0.45 * budget_bytes:
            optimizer = "minsr"
            opt_specific = {
                "minsr_jac_dtype": "float32",
                "minsr_damping_mode": "isotropic",
                "minsr_iso_damping": 1e-3,
                "minsr_spring_mu": mu_val,
                "minsr_gram_precision": None,
            }
        else:
            optimizer = "streaming_cgsr"
            opt_specific = {"cg_damping": 1e-3, "cg_iters": 25, "cg_tol": 1e-6, "cg_mu": mu_val}
        momentum_beta = 0.0
    else:
        if n_dev > 1:
            optimizer = "streaming_kfac"
            opt_specific = {
                "kfac_damping": 1e-3,
                "kfac_ema_decay": 0.95,
                "kfac_norm_constraint": 1e-3,
                "kfac_centered": True,
            }
        else:
            optimizer = "streaming_spring"
            opt_specific = {
                "spring_damping": 1e-3,
                "spring_mu": mu_val,
                "spring_shuffle": True,
                "spring_relax": 1.0,
                "spring_epochs": 3,
            }
        momentum_beta = 0.0

    step_kwargs = {
        "optimizer": optimizer,
        "momentum_beta": momentum_beta,
        "mcmc_proposal": resolved_prop,
        "mcmc_aniso_ratio": mcmc_aniso_ratio,
        "mcmc_aniso_rc": mcmc_aniso_rc,
        "mcmc_aniso_z_thresh": 1.5,
        "clip_mode": "fubini_study",
        "fs_norm_constraint": fs_norm_constraint,
        "max_update_norm": 10.0,
        "coupling_guard": True,
        **opt_specific,
    }
    burnin_kwargs = {
        "burnin_steps": burnin_steps,
        "step_size": init_step_size,
        "proposal": resolved_prop,
        "aniso_ratio": mcmc_aniso_ratio,
        "aniso_rc": mcmc_aniso_rc,
        "aniso_z_thresh": 1.5,
        "adapt_every": burnin_adapt_every,
        "adapt_factor": burnin_adapt_factor,
    }
    rationale = (
        f"Z_max={z_max:.1f}, N_e={n_e}, N_w={n_w}, P={n_params}, n_devices={n_dev}, regime={regime!r}, "
        f"effective_budget={budget_gb:.2f} GiB/dev: "
        + f"selected proposal={resolved_prop!r}"
        + (f" (gamma={mcmc_aniso_ratio:.1f}, r_c={mcmc_aniso_rc:.3f} Bohr)" if is_heavy else "")
        + f", optimizer={optimizer!r} (projected_mu={mu_val:.2f}), "
        + f"clip_mode='fubini_study' (delta_FS={fs_norm_constraint:.4f}), "
        + f"recommended_lr={recommended_lr:.4f}, momentum_beta={momentum_beta:.2f}."
    )
    return {
        "is_heavy_core_valence": is_heavy,
        "regime": regime,
        "n_devices": n_dev,
        "is_sharded": (n_dev > 1),
        "z_max": z_max,
        "n_e": n_e,
        "n_w": n_w,
        "n_params": n_params,
        "effective_memory_budget_gb": budget_gb,
        "device_memory_limit_gb": device_limit_gb,
        "micro_batch": micro_batch,
        "optimizer": optimizer,
        "mcmc_proposal": resolved_prop,
        "mcmc_aniso_ratio": mcmc_aniso_ratio,
        "mcmc_aniso_rc": mcmc_aniso_rc,
        "mcmc_aniso_z_thresh": 1.5,
        "clip_mode": "fubini_study",
        "fs_norm_per_electron": float(fs_norm_per_electron),
        "fs_norm_constraint": fs_norm_constraint,
        "fs_norm_constraint_production": fs_norm_production,
        "fs_norm_constraint_cold": fs_norm_cold,
        "max_update_norm": 10.0,
        "projected_spring_mu": mu_val,
        "momentum_beta": momentum_beta,
        "recommended_lr": recommended_lr,
        "recommended_lr_production": lr_production,
        "recommended_lr_cold": lr_cold,
        "init_step_size": init_step_size,
        "burnin_steps": burnin_steps,
        "burnin_adapt_every": burnin_adapt_every,
        "burnin_adapt_factor": burnin_adapt_factor,
        "step_kwargs": step_kwargs,
        "burnin_kwargs": burnin_kwargs,
        "rationale": rationale,
    }


def make_coupled_vmc_step(spec, micro_batch=None, n_devices=1, memory_budget_gb=None,
                          prefer_exact=True, regime="production", **overrides):
    """Zero-footgun VMC step constructor pairing sampler, exact SR optimizer, and FS trust region.

    Dispatches automatically to ``make_sharded_vmc_step`` when ``n_devices > 1``.
    Returns ``(step_fn, config)`` where ``config`` is the dictionary produced by
    ``recommend_coupled_config`` (with any explicit ``overrides`` applied).
    """
    n_dev = int(n_devices)
    cfg = recommend_coupled_config(
        spec, n_devices=n_dev, memory_budget_gb=memory_budget_gb,
        prefer_exact=prefer_exact, regime=regime,
    )
    mb = cfg["micro_batch"] if micro_batch is None else int(micro_batch)
    kwargs = dict(cfg["step_kwargs"])
    kwargs.update(overrides)
    cfg = dict(cfg)
    cfg["micro_batch"] = mb
    cfg["step_kwargs"] = kwargs
    cfg["optimizer"] = kwargs["optimizer"]
    if n_dev > 1:
        step_fn = make_sharded_vmc_step(spec, mb, n_devices=n_dev, **kwargs)
    else:
        step_fn = make_vmc_step(spec, mb, **kwargs)
    return step_fn, cfg


def make_coupled_burnin_fn(spec, micro_batch=None, burnin_steps=None,
                           return_step_size=True, **overrides):
    """Zero-footgun adaptive burn-in constructor matching ``make_coupled_vmc_step``."""
    cfg = recommend_coupled_config(spec)
    mb = cfg["micro_batch"] if micro_batch is None else int(micro_batch)
    kwargs = dict(cfg["burnin_kwargs"])
    if burnin_steps is not None:
        kwargs["burnin_steps"] = int(burnin_steps)
    kwargs["return_step_size"] = bool(return_step_size)
    kwargs.update(overrides)
    burnin_fn = make_burnin_fn(spec, mb, **kwargs)
    return burnin_fn, cfg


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
