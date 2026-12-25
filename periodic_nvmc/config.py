"""Shared configuration constants, dtype/precision utilities, and spec helpers."""

import math

import numpy as np

import jax

# Enable x64 unconditionally so mixed_fp32 retains float64/complex128 physics & algebra.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from jax import lax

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
ENVELOPE_TYPES = ("per_orbital", "shared")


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


def _has_z_feature(params, has_atoms):
    if not has_atoms:
        return False
    return int(params["w1_in"].shape[0]) == 14


def _is_heg_trans_inv(params, has_atoms):
    """True if parameter dict uses translation-invariant 2-channel spin 1e HEG features."""
    return (not has_atoms) and (int(params["w1_in"].shape[0]) == 2)


def _is_per_orbital_env(params):
    """True if parameter dict uses per-orbital learnable periodic atomic envelopes."""
    return "env_pi_up" in params


def _cast_trunk_params(params, trunk_dtype):
    out = dict(params)
    for k, v in params.items():
        if _is_trunk_key(k) and v.dtype != trunk_dtype:
            out[k] = v.astype(trunk_dtype)
    return out


def _spec_dtypes(spec):
    tdt = jnp.dtype(spec.get("trunk_dtype", spec.get("dtype", "float64")))
    pdt = jnp.dtype(spec.get("phys_dtype", spec.get("dtype", "float64")))
    return tdt, pdt


def _spec_lattice(spec):
    ew = spec["ewald"]
    return ew["L_mat"] if "L_mat" in ew else ew["L"]


def _spec_kvecs(spec):
    """Return ``(kvecs_up_arr, kvecs_dn_arr)`` with backward compatibility for legacy specs."""
    if "kvecs_up_arr" in spec and "kvecs_dn_arr" in spec:
        return spec["kvecs_up_arr"], spec["kvecs_dn_arr"]
    kv = spec["kvecs_arr"]
    return kv, kv


def _kfac_orbital_specs(n_up, n_dn):
    """Return non-empty orbital Kronecker block ``(key, n_sig)`` pairs for KFAC."""
    specs = []
    if int(n_up) > 0:
        specs.extend((("orb_up_re", int(n_up)), ("orb_up_im", int(n_up))))
    if int(n_dn) > 0:
        specs.extend((("orb_dn_re", int(n_dn)), ("orb_dn_im", int(n_dn))))
    return tuple(specs)
