#!/usr/bin/env python3
"""Production GPU Benchmark & Convergence Driver for Periodic NN-VMC (GPU Deep Integration).

Directly addresses the publication-readiness benchmarks on NVIDIA A100/H100 GPUs:
  1. `verify`          : Machine-precision verification of non-orthogonal 3x3 Ewald (NaCl
                         Madelung, LiH prim/conv invariance, triclinic kappa-invariance),
                         Forward Laplacian (`left_tiled` scan_dets=True/False & `unblocked`)
                         vs exact jax.hessian, Bloch twist periodicity, heteronuclear Kato
                         cusps (Z_Li=3, Z_H=1), and streaming KFAC/SPRING.
  2. `precision`       : Production-width precision gate (float64 vs mixed_fp32 IEEE highest
                         vs mixed_fp32 TF32 default vs pure_fp32) covering both single-step
                         energy/gradient accuracy AND multi-step trajectory drift.
  3. `vram_scaling`    : Memory & throughput scaling sweep across MinSR, Streaming-KFAC, and
                         Streaming-SPRING over walker count N_w and production widths (d1=128/256,
                         L=3/4, n_det=8/16), recording XLA static temp bytes, live GPU peak VRAM,
                         ms/step, and explicit OOM boundaries (supports --donate-carry).
  4. `kernel_ablation` : Direct ablation comparing `left_tiled` (scan_dets=True/False) vs
                         `unblocked` vs archived `paper_ref_baseline` across E_L, MCMC forward
                         (`ref_log_psi_complex`), and Pass-2 VJP (`_log_psi_re_im_grads_single`).
  5. `folx_compare`    : Apples-to-apples GPU benchmark against official `folx`
                         (folx.forward_laplacian, unbatched and micro-batched) and standard JAX
                         nested autodiff on the identical wavefunction `ref_log_psi_complex`,
                         with automatic numerical parity gating and OOM capture.
  6. `train`           : Production VMC optimization (LiH 32e/64e/108e/128e + optional EOS sweep,
                         HEG 14e/54e/114e, H-chain) with periodic checkpointing, frozen-parameter
                         inference, Flyvbjerg-Petersen reblocking (SE, tau_int, N_eff), and
                         3rd-order Birch-Murnaghan EOS fit when multiple lattice constants are given.
  7. `multigpu`        : Multi-GPU strong/weak scaling via `jax.pmap` for both `streaming_kfac`
                         and `minsr`, verifying 1-GPU vs K-GPU numerical parity and parallel
                         efficiency.
  8. `all`             : Runs env -> verify -> precision -> vram_scaling -> kernel_ablation ->
                         folx_compare -> multigpu and writes a Markdown summary report.

Recommended GPU environment variables before launching:
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export JAX_COMPILATION_CACHE_DIR=/tmp/jax_vmc_cache
"""

import argparse
import csv
import gc as pygc
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from periodic_nvmc import core as gc

try:
    import folx
    HAS_FOLX = True
    FOLX_VERSION = getattr(folx, "__version__", "installed")
except Exception:
    folx = None
    HAS_FOLX = False
    FOLX_VERSION = None


# =============================================================================
# Presets & Helpers
# =============================================================================

ARCH_PRESETS = {
    "tiny":   dict(d1=16,  d2=8,  n_det=2,  n_layers=2, spin_split=True),
    "toy":    dict(d1=24,  d2=12, n_det=4,  n_layers=2, spin_split=False),
    "medium": dict(d1=128, d2=32, n_det=8,  n_layers=3, spin_split=True),
    "prod":   dict(d1=256, d2=32, n_det=16, n_layers=4, spin_split=True),
}


def resolve_arch(args):
    base = dict(ARCH_PRESETS[args.arch])
    if getattr(args, "d1", None) is not None:
        base["d1"] = int(args.d1)
    if getattr(args, "d2", None) is not None:
        base["d2"] = int(args.d2)
    if getattr(args, "n_det", None) is not None:
        base["n_det"] = int(args.n_det)
    if getattr(args, "n_layers", None) is not None:
        base["n_layers"] = int(args.n_layers)
    if getattr(args, "no_spin_split", False):
        base["spin_split"] = False
    return base


def _resolve_coord_arg(val):
    """Map CLI --coord-block <= 0 to None (backend-aware auto tiling in periodic_nvmc.core)."""
    if val is None or int(val) <= 0:
        return None
    return int(val)


_SHARDED_COUPLED_KEYS = (
    "momentum_beta",
    "minsr_jac_dtype",
    "minsr_damping_mode",
    "minsr_iso_damping",
    "minsr_spring_mu",
    "minsr_gram_precision",
    "mcmc_proposal",
    "mcmc_aniso_ratio",
    "mcmc_aniso_rc",
    "mcmc_aniso_z_thresh",
    "clip_mode",
    "max_update_norm",
    "fs_norm_constraint",
    "coupling_guard",
    "cg_damping",
    "cg_iters",
    "cg_tol",
    "cg_mu",
    "kfac_damping",
    "kfac_ema_decay",
    "kfac_norm_constraint",
    "kfac_centered",
)


def _resolve_coupled_options(args, spec, opt_override=None, n_devices=1):
    """Resolve v0.2.0 coupled sampler-optimizer kwargs from CLI args and optional --coupled-regime."""
    regime = getattr(args, "coupled_regime", "none") or "none"
    if regime in ("production", "cold_start"):
        prefer_exact = (opt_override != "streaming_spring")
        cfg = gc.recommend_coupled_config(
            spec,
            n_devices=n_devices,
            memory_budget_gb=getattr(args, "memory_budget_gb", None),
            prefer_exact=prefer_exact,
            regime=regime,
        )
        step_kw = dict(cfg["step_kwargs"])
        burnin_kw = dict(cfg["burnin_kwargs"])
        rec_lr = float(cfg["recommended_lr"])
        init_ss = float(cfg["init_step_size"])
        eff_opt = cfg["optimizer"] if opt_override is None else str(opt_override)
        step_kw["optimizer"] = eff_opt
        if eff_opt != "minsr":
            for k in ("minsr_jac_dtype", "minsr_damping_mode", "minsr_iso_damping",
                      "minsr_spring_mu", "minsr_gram_precision"):
                step_kw.pop(k, None)
        if eff_opt != "streaming_spring":
            for k in ("spring_damping", "spring_mu", "spring_shuffle", "spring_relax", "spring_epochs"):
                step_kw.pop(k, None)
        if eff_opt != "streaming_cgsr":
            for k in ("cg_damping", "cg_iters", "cg_tol", "cg_mu"):
                step_kw.pop(k, None)
        if eff_opt == "minsr":
            step_kw.setdefault("minsr_damping_mode", "isotropic")
            step_kw.setdefault("minsr_iso_damping", 1e-3)
            step_kw.setdefault("minsr_spring_mu", float(cfg["projected_spring_mu"]))
            step_kw.setdefault("minsr_gram_precision", None)
        elif eff_opt == "streaming_spring":
            step_kw.setdefault("spring_damping", 1e-3)
            step_kw.setdefault("spring_mu", float(cfg["projected_spring_mu"]))
            step_kw.setdefault("spring_shuffle", True)
            step_kw.setdefault("spring_relax", 1.0)
            step_kw.setdefault("spring_epochs", 3)
        elif eff_opt == "streaming_cgsr":
            step_kw.setdefault("cg_damping", 1e-3)
            step_kw.setdefault("cg_iters", 25)
            step_kw.setdefault("cg_tol", 1e-6)
            step_kw.setdefault("cg_mu", float(cfg["projected_spring_mu"]))
    else:
        cfg = None
        eff_opt = "streaming_kfac" if opt_override is None else str(opt_override)
        step_kw = {"optimizer": eff_opt}
        burnin_kw = {
            "burnin_steps": 50,
            "step_size": 0.40,
            "proposal": "isotropic",
            "aniso_ratio": 3.2,
            "aniso_rc": None,
            "aniso_z_thresh": 1.5,
            "adapt_every": 5,
            "adapt_factor": 1.02,
        }
        rec_lr = None
        init_ss = 0.40

    # Apply explicit CLI overrides cleanly on top of regime defaults
    if getattr(args, "mcmc_proposal", None) is not None:
        step_kw["mcmc_proposal"] = args.mcmc_proposal
        burnin_kw["proposal"] = args.mcmc_proposal
    if getattr(args, "mcmc_aniso_ratio", None) is not None:
        step_kw["mcmc_aniso_ratio"] = float(args.mcmc_aniso_ratio)
        burnin_kw["aniso_ratio"] = float(args.mcmc_aniso_ratio)
    if getattr(args, "mcmc_aniso_rc", None) is not None:
        step_kw["mcmc_aniso_rc"] = float(args.mcmc_aniso_rc)
        burnin_kw["aniso_rc"] = float(args.mcmc_aniso_rc)
    if getattr(args, "clip_mode", None) is not None:
        step_kw["clip_mode"] = args.clip_mode
    if getattr(args, "fs_norm_constraint", None) is not None:
        step_kw["fs_norm_constraint"] = float(args.fs_norm_constraint)
    if getattr(args, "minsr_spring_mu", None) is not None and eff_opt == "minsr":
        step_kw["minsr_spring_mu"] = float(args.minsr_spring_mu)
    if getattr(args, "minsr_jac_dtype", None) is not None and eff_opt == "minsr":
        val = args.minsr_jac_dtype.strip().lower()
        step_kw["minsr_jac_dtype"] = None if val in ("none", "auto") else val
    if getattr(args, "minsr_gram_precision", None) is not None and eff_opt == "minsr":
        val = args.minsr_gram_precision.strip().lower()
        step_kw["minsr_gram_precision"] = None if val in ("none", "auto", "inherit") else val
    if getattr(args, "momentum_beta", None) is not None:
        step_kw["momentum_beta"] = float(args.momentum_beta)
    if getattr(args, "spring_epochs", None) is not None and eff_opt == "streaming_spring":
        step_kw["spring_epochs"] = int(args.spring_epochs)
    if getattr(args, "no_coupling_guard", False):
        step_kw["coupling_guard"] = False

    return eff_opt, step_kw, burnin_kw, rec_lr, init_ss, cfg


def _filter_sharded_kwargs(step_kw):
    return {k: v for k, v in step_kw.items() if k in _SHARDED_COUPLED_KEYS}


def build_system_spec(system_name, n_walkers, mode="mixed_fp32", arch=None,
                      n_twists=1, seed=301, mcmc_steps=10, a_bohr=7.674,
                      rs=1.5, n_real=None, n_rec=None, n_up=None,
                      envelope_type=None, heg_trans_inv=None):
    """Unified builder for Rock-Salt LiH, 3D HEG, and 1D H-chain systems."""
    arch = dict(ARCH_PRESETS["medium"] if arch is None else arch)
    key = system_name.strip().lower()
    if key.startswith("lih-"):
        tag = key[4:]
        lih_map = {
            "4e":   ("primitive",    (1, 1, 1)),
            "8e":   ("primitive",    (2, 1, 1)),
            "16e":  ("conventional", (1, 1, 1)),
            "32e":  ("primitive",    (2, 2, 2)),
            "64e":  ("conventional", (2, 2, 1)),
            "108e": ("primitive",    (3, 3, 3)),
            "128e": ("conventional", (2, 2, 2)),
        }
        if tag not in lih_map:
            raise ValueError(f"Unsupported LiH preset {system_name!r}; choose from {sorted(lih_map)}")
        cell_type, sc = lih_map[tag]
        twists = np.zeros((1, 3), dtype=np.float64) if n_twists == 1 else None
        if n_twists > 1:
            # Generate deterministic Monkhorst-Pack-like or Sobol-like twist grid
            rng = np.random.default_rng(seed + 777)
            twists = rng.uniform(-0.5, 0.5, size=(n_twists, 3))
            twists[0] = 0.0
        return gc.make_lih_spec(
            supercell=sc, a_bohr=a_bohr, cell_type=cell_type,
            n_walkers=n_walkers, seed=seed, dtype=mode,
            d1=arch["d1"], d2=arch["d2"], n_det=arch["n_det"],
            n_layers=arch["n_layers"], spin_split=arch["spin_split"],
            mcmc_steps=mcmc_steps, twists=twists, n_real=n_real, n_rec=n_rec,
            n_up=n_up, envelope_type="per_orbital" if envelope_type is None else envelope_type,
        )
    if key.startswith("heg-"):
        n_e = int(key[4:].rstrip("e"))
        return gc.make_heg_spec(
            n_e=n_e, n_walkers=n_walkers, n_twists=n_twists, seed=seed,
            dtype=mode, r_s=rs, d1=arch["d1"], d2=arch["d2"],
            n_det=arch["n_det"], n_layers=arch["n_layers"],
            spin_split=arch["spin_split"], mcmc_steps=mcmc_steps,
            n_real=n_real, n_rec=n_rec,
            n_up=n_up, heg_trans_inv=True if heg_trans_inv is None else bool(heg_trans_inv),
        )
    if key.startswith("hchain-"):
        n_e = int(key[7:].rstrip("e"))
        return gc.make_hchain_spec(
            n_e=n_e, n_walkers=n_walkers, n_twists=n_twists, seed=seed,
            dtype=mode, d1=arch["d1"], d2=arch["d2"],
            n_det=arch["n_det"], n_layers=arch["n_layers"],
            spin_split=arch["spin_split"], mcmc_steps=mcmc_steps,
            n_real=n_real, n_rec=n_rec,
            n_up=n_up, envelope_type="per_orbital" if envelope_type is None else envelope_type,
        )
    raise ValueError(
        f"Unknown system {system_name!r}. Use lih-{{4e,8e,16e,32e,64e,108e,128e}}, "
        f"heg-<N>e (e.g. heg-14e, heg-54e, heg-114e), or hchain-<N>e."
    )


def get_device_mem_stats():
    """Return live/peak device memory in MB across local devices (GPU/TPU; None on CPU)."""
    devs = jax.local_devices()
    out = []
    for d in devs:
        try:
            st = d.memory_stats()
            if st:
                out.append({
                    "device": str(d),
                    "bytes_in_use_MB": st.get("bytes_in_use", 0) / 1e6,
                    "peak_bytes_in_use_MB": st.get("peak_bytes_in_use", 0) / 1e6,
                    "bytes_limit_MB": st.get("bytes_limit", 0) / 1e6,
                })
        except Exception:
            pass
    return out


def reset_peak_mem():
    for d in jax.local_devices():
        try:
            if hasattr(d, "reset_memory_stats"):
                d.reset_memory_stats()
        except Exception:
            pass


def peak_vram_mb():
    stats = get_device_mem_stats()
    if not stats:
        return None
    return float(max(s["peak_bytes_in_use_MB"] for s in stats))


def compiled_memory_mb(compiled):
    try:
        ma = compiled.memory_analysis()
        if ma is None:
            return {"temp_MB": None, "arg_MB": None, "out_MB": None}
        return {
            "temp_MB": float(ma.temp_size_in_bytes) / 1e6,
            "arg_MB": float(ma.argument_size_in_bytes) / 1e6,
            "out_MB": float(ma.output_size_in_bytes) / 1e6,
        }
    except Exception:
        return {"temp_MB": None, "arg_MB": None, "out_MB": None}


def is_oom_error(exc):
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(k in msg for k in ("resource_exhausted", "out of memory", "oom", "cublas_status_alloc_failed"))


def ensure_out_dir(out_dir):
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def configure_xla_cache(cache_dir):
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        try:
            jax.config.update("jax_compilation_cache_dir", str(cache_dir))
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        except Exception:
            pass


# =============================================================================
# 1. Environment Probe (`env`)
# =============================================================================

def cmd_env(args):
    devs = jax.local_devices()
    info = {
        "tag": "env",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "jax_version": jax.__version__,
        "default_backend": jax.default_backend(),
        "n_devices": len(devs),
        "devices": [str(d) for d in devs],
        "device_kinds": [getattr(d, "device_kind", "unknown") for d in devs],
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "default_matmul_precision": str(gc.get_precision()),
        "folx_available": HAS_FOLX,
        "folx_version": FOLX_VERSION,
        "xla_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "unset"),
        "compilation_cache_dir": args.xla_cache or os.environ.get("JAX_COMPILATION_CACHE_DIR", "unset"),
        "device_memory": get_device_mem_stats(),
    }
    out_dir = ensure_out_dir(args.out_dir)
    write_json(out_dir / "env.json", info)
    print("@@RESULT@@ " + json.dumps(info))
    return info


# =============================================================================
# 2. Physics & Algorithm Verification Gate (`verify`)
# =============================================================================

def cmd_verify(args):
    gc.set_precision("highest")
    res = {"tag": "verify", "checks": {}}
    rng = np.random.default_rng(42)

    # 2a. NaCl Madelung constant (primitive FCC vs conventional cubic)
    a_nacl = 2.0
    L_prim = 0.5 * a_nacl * np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
    ions_prim = np.array([[0., 0., 0.], [0.5, 0.5, 0.5]]) @ L_prim.T
    ew_prim = gc.build_ewald_params(L_prim, n_real=None, n_rec=None, atoms=ions_prim, charges=np.array([1.0, -1.0]))
    L_conv = a_nacl * np.eye(3)
    ions_conv = np.array([
        [0., 0., 0.], [0.5, 0.5, 0.], [0.5, 0., 0.5], [0., 0.5, 0.5],
        [0.5, 0.5, 0.5], [0., 0., 0.5], [0., 0.5, 0.], [0.5, 0., 0.],
    ]) * a_nacl
    ew_conv = gc.build_ewald_params(L_conv, n_real=None, n_rec=None, atoms=ions_conv,
                                    charges=np.array([1., 1., 1., 1., -1., -1., -1., -1.]))
    M_exact = 1.7475645946331822
    e0 = jnp.zeros((0, 3), dtype=gc.F64)
    M_p = -float(gc.fast_crystal_potential_energy(e0, jnp.asarray(ions_prim), ew_prim))
    M_c = -float(gc.fast_crystal_potential_energy(e0, jnp.asarray(ions_conv), ew_conv)) / 4.0
    res["checks"]["nacl_madelung"] = {
        "exact": M_exact, "prim_err": abs(M_p - M_exact), "conv_err": abs(M_c - M_exact),
        "pass": max(abs(M_p - M_exact), abs(M_c - M_exact)) < 1e-12,
    }

    # 2b. LiH primitive (4e) vs conventional (16e) Ewald V/FU invariance
    sp_p = gc.make_lih_spec(supercell=(1, 1, 1), cell_type="primitive", n_walkers=2, dtype="float64",
                            d1=16, d2=8, n_det=2, n_layers=2, n_real=None, n_rec=None)
    sp_c = gc.make_lih_spec(supercell=(1, 1, 1), cell_type="conventional", n_walkers=2, dtype="float64",
                            d1=16, d2=8, n_det=2, n_layers=2, n_real=None, n_rec=None)
    r_p = rng.uniform(0.05, 0.95, size=(4, 3)) @ sp_p["L_mat"].T
    shifts = np.array([[0., 0., 0.], [0.5, 0.5, 0.], [0.5, 0., 0.5], [0., 0.5, 0.5]]) * 7.674
    r_c = np.asarray(gc.wrap_positions(jnp.asarray(np.vstack([r_p + sh for sh in shifts])), sp_c["ewald"]["L_mat"]))
    Vp = float(gc.fast_crystal_potential_energy(jnp.asarray(r_p), sp_p["atoms"], sp_p["ewald"], sp_p["charges"]))
    Vc = float(gc.fast_crystal_potential_energy(jnp.asarray(r_c), sp_c["atoms"], sp_c["ewald"], sp_c["charges"])) / 4.0
    res["checks"]["lih_prim_vs_conv_ewald"] = {
        "V_prim_per_FU": Vp, "V_conv_per_FU": Vc, "abs_diff": abs(Vp - Vc),
        "pass": abs(Vp - Vc) < 1e-11,
    }

    # 2c. Skewed triclinic heteronuclear Forward Laplacian vs jax.hessian
    L_tri = np.array([[6.4, 1.3, 0.7], [0.0, 5.9, -1.1], [0.0, 0.0, 7.1]], dtype=np.float64)
    ions_tri = np.array([[0.05, 0.10, 0.08], [0.55, 0.48, 0.52], [0.22, 0.77, 0.35], [0.81, 0.19, 0.88]]) @ L_tri.T
    z_tri = np.array([3.0, 1.0, 2.0, 1.0])
    r_tri = jnp.asarray(rng.uniform(0.0, 1.0, size=(7, 3)) @ L_tri.T)
    kv_u = gc.get_closed_shell_kvecs(4, L_tri, twist_frac=np.array([0.17, -0.23, 0.31]))
    kv_d = gc.get_closed_shell_kvecs(3, L_tri, twist_frac=np.array([0.17, -0.23, 0.31]))
    p_tri = gc.init_ref_params(jax.random.PRNGKey(123), 7, 4, d1=16, d2=8, n_det=3,
                               has_atoms=True, n_layers=3, spin_split=True, has_z_feature=True)

    def f_re(x):
        return jnp.real(gc.ref_log_psi_complex(p_tri, x, kv_u, kv_d, jnp.asarray(L_tri), 4,
                                               atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri)))
    def f_im(x):
        return jnp.imag(gc.ref_log_psi_complex(p_tri, x, kv_u, kv_d, jnp.asarray(L_tri), 4,
                                               atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri)))
    g_re, g_im = jax.grad(f_re)(r_tri), jax.grad(f_im)(r_tri)
    h_re = jax.hessian(f_re)(r_tri).reshape(-1, r_tri.size)
    h_im = jax.hessian(f_im)(r_tri).reshape(-1, r_tri.size)
    t_ref = (-0.5 * (jnp.trace(h_re) + jnp.sum(g_re ** 2 - g_im ** 2))
             - 0.5j * (jnp.trace(h_im) + 2.0 * jnp.sum(g_re * g_im)))
    t_an = gc.analytical_ke(p_tri, r_tri, kv_u, kv_d, jnp.asarray(L_tri), 4,
                            atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri),
                            coord_block_size=5, scan_dets=True, bloch_strategy="left_tiled")
    t_an_noscan = gc.analytical_ke(p_tri, r_tri, kv_u, kv_d, jnp.asarray(L_tri), 4,
                                   atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri),
                                   coord_block_size=5, scan_dets=False, bloch_strategy="left_tiled")
    t_an_unb = gc.analytical_ke(p_tri, r_tri, kv_u, kv_d, jnp.asarray(L_tri), 4,
                                atoms=jnp.asarray(ions_tri), charges=jnp.asarray(z_tri),
                                coord_block_size=5, scan_dets=False, bloch_strategy="unblocked")
    fl_err_re = float(abs(jnp.real(t_an - t_ref)))
    fl_err_im = float(abs(jnp.imag(t_an - t_ref)))
    fl_err_noscan = float(abs(t_an_noscan - t_ref))
    fl_err_unb = float(abs(t_an_unb - t_ref))
    res["checks"]["triclinic_het_forward_laplacian"] = {
        "err_T_re": fl_err_re, "err_T_im": fl_err_im,
        "err_left_tiled_noscan": fl_err_noscan,
        "err_unblocked": fl_err_unb,
        "pass": max(fl_err_re, fl_err_im, fl_err_noscan, fl_err_unb) < 1e-11,
    }

    # 2d. LiH antisymmetry, Bloch periodicity (odd shift), and Kato cusp cancellation
    sp8 = gc.make_lih_spec(supercell=(2, 1, 1), cell_type="primitive", n_walkers=8, dtype="float64",
                           d1=24, d2=8, n_det=3, n_layers=3, spin_split=True, n_real=None, n_rec=None)
    p8, L8, at8, z8 = sp8["params"], sp8["ewald"]["L_mat"], sp8["atoms"], sp8["charges"]
    nu8 = int(sp8["n_up"])
    tw = np.array([0.25, 0.125, -0.125])
    B8 = 2.0 * np.pi * np.linalg.inv(sp8["L_mat"]).T
    kt = B8 @ tw
    kv8 = gc.get_closed_shell_kvecs(nu8, sp8["L_mat"], twist_frac=tw)
    r0 = sp8["walkers"][0, 0]
    psi0 = complex(np.exp(complex(gc.ref_log_psi_complex(p8, r0, kv8, kv8, L8, nu8, atoms=at8, charges=z8))))
    r_sw = r0.at[0].set(r0[1]).at[1].set(r0[0])
    psi_sw = complex(np.exp(complex(gc.ref_log_psi_complex(p8, r_sw, kv8, kv8, L8, nu8, atoms=at8, charges=z8))))
    R_sh = jnp.asarray(np.array([1.0, 2.0, -1.0]) @ sp8["L_mat"].T)
    r_bl = r0.at[0].set(r0[0] + R_sh)
    psi_bl = complex(np.exp(complex(gc.ref_log_psi_complex(p8, r_bl, kv8, kv8, L8, nu8, atoms=at8, charges=z8))))
    exp_ph = np.exp(1j * float(np.dot(kt, np.asarray(R_sh))))
    antisym_err = abs(psi_sw / psi0 + 1.0)
    bloch_err = abs(psi_bl / psi0 - exp_ph)

    u_dir = jnp.array([1.0, 0.7, -0.4]) / jnp.linalg.norm(jnp.array([1.0, 0.7, -0.4]))
    li_pos = at8[int(np.where(np.asarray(z8) == 3.0)[0][0])]
    h_pos = at8[int(np.where(np.asarray(z8) == 1.0)[0][0])]
    cusp_res = {}
    for cname, fn_pos in [
        ("e_Li_Z3", lambda d: r0.at[0].set(li_pos + d * u_dir)),
        ("e_H_Z1",  lambda d: r0.at[0].set(h_pos + d * u_dir)),
        ("ee_anti", lambda d: r0.at[0].set(r0[nu8] + d * u_dir)),
    ]:
        e_vals, v_vals = [], []
        for d in (2e-3, 5e-4):
            rx = fn_pos(d)
            tc = gc.analytical_ke(p8, rx, kv8, kv8, L8, nu8, atoms=at8, charges=z8)
            ve = gc.fast_crystal_potential_energy(rx, at8, sp8["ewald"], z8)
            e_vals.append(float(jnp.real(tc) + ve))
            v_vals.append(float(ve))
        cusp_res[cname] = {
            "dEL_Ha": abs(e_vals[1] - e_vals[0]),
            "dV_Ha": abs(v_vals[1] - v_vals[0]),
            "pass": abs(e_vals[1] - e_vals[0]) < 5.0 and abs(v_vals[1] - v_vals[0]) > 1000.0,
        }
    res["checks"]["lih_symmetry_and_cusps"] = {
        "antisym_err": float(antisym_err),
        "bloch_odd_shift_err": float(bloch_err),
        "cusps": cusp_res,
        "pass": antisym_err < 1e-13 and bloch_err < 1e-13 and all(c["pass"] for c in cusp_res.values()),
    }

    # 2e. Streaming KFAC & Streaming SPRING exactness
    sp_opt = gc.make_lih_spec(supercell=(2, 1, 1), cell_type="primitive", n_walkers=16, dtype="float64",
                              d1=16, d2=8, n_det=2, n_layers=3, spin_split=True, mcmc_steps=0,
                              n_real=2, n_rec=3)
    kv_b = jnp.repeat(sp_opt["kvecs_arr"], 16, axis=0)
    op_step = gc.make_operator_step(sp_opt, micro_batch=8, coord_block_size=8)
    _, g_op = op_step(sp_opt["params"], sp_opt["walkers"][0], kv_b)
    el_b, _, _ = gc.make_energy_fn(sp_opt, coord_block_size=8)
    de_all = gc.ref_clip_and_center_el(el_b(sp_opt["params"], sp_opt["walkers"][0], kv_b))
    g_w, *_ = jax.vmap(
        lambda rr, de: gc._kfac_single_walker_stats(
            sp_opt["params"], rr, sp_opt["kvecs_arr"][0], de, sp_opt["ewald"]["L_mat"],
            sp_opt["n_e"], sp_opt["n_up"], sp_opt["atoms"], sp_opt["charges"], gc.F64, gc.F64
        )
    )(sp_opt["walkers"][0], de_all)
    g_kf = jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), g_w)
    kfac_g_err = max(float(jnp.max(jnp.abs(a - b)))
                     for a, b in zip(jax.tree_util.tree_leaves(g_op), jax.tree_util.tree_leaves(g_kf)))

    s_minsr = gc.make_vmc_step(sp_opt, micro_batch=16, coord_block_size=8, optimizer="minsr",
                               minsr_damping_mode="isotropic", minsr_iso_damping=1e-4, momentum_beta=0.0)
    s_spr = gc.make_vmc_step(sp_opt, micro_batch=16, coord_block_size=8, optimizer="streaming_spring",
                             spring_damping=1e-4, spring_mu=0.0)
    cm, _ = s_minsr(gc.init_carry(sp_opt, optimizer="minsr"), jnp.asarray(1e-2))
    cs, _ = s_spr(gc.init_carry(sp_opt, optimizer="streaming_spring"), jnp.asarray(1e-2))
    spr_err = max(float(jnp.max(jnp.abs(a - b)))
                  for a, b in zip(jax.tree_util.tree_leaves(cm[0]), jax.tree_util.tree_leaves(cs[0])))
    res["checks"]["streaming_optimizers"] = {
        "kfac_pass2_grad_err": kfac_g_err,
        "spring_fullblock_vs_minsr_err": spr_err,
        "pass": kfac_g_err < 1e-12 and spr_err < 1e-12,
    }

    # 2f. v0.2.0 Coupled Sampler-Optimizer Remediation Gate
    prop_lih, _, rc_lih, z_lih = gc._resolve_mcmc_proposal(
        "auto", sp_opt["atoms"], charges=sp_opt["charges"]
    )
    cfg_prod = gc.recommend_coupled_config(sp_opt, regime="production")
    cfg_cold = gc.recommend_coupled_config(sp_opt, regime="cold_start")
    s_proj, _ = gc.make_coupled_vmc_step(
        sp_opt, micro_batch=16, regime="production",
        coord_block_size=8, return_metrics=True,
    )
    c_proj = gc.init_carry(sp_opt, step_size=cfg_prod["init_step_size"], optimizer=cfg_prod["optimizer"])
    c_proj, (e_p1, v_p1, m_p1) = s_proj(c_proj, jnp.asarray(cfg_prod["recommended_lr"]))
    c_proj, (e_p2, v_p2, m_p2) = s_proj(c_proj, jnp.asarray(cfg_prod["recommended_lr"]))
    s_spr3 = gc.make_vmc_step(
        sp_opt, micro_batch=8, coord_block_size=8, optimizer="streaming_spring",
        spring_damping=1e-3, spring_mu=0.85, spring_epochs=3,
        mcmc_proposal="core_valence_aniso", clip_mode="fubini_study",
        fs_norm_constraint=0.08, momentum_beta=0.0, return_metrics=True,
    )
    c_spr3 = gc.init_carry(sp_opt, step_size=cfg_prod["init_step_size"], optimizer="streaming_spring")
    c_spr3, (e_s3, v_s3, m_s3) = s_spr3(c_spr3, jnp.asarray(cfg_prod["recommended_lr"]))
    coupled_pass = (
        prop_lih == "core_valence_aniso"
        and abs(cfg_prod["fs_norm_constraint"] - 0.08) < 1e-12
        and abs(cfg_cold["fs_norm_constraint"] - round(0.15 * math.sqrt(sp_opt["n_e"]), 4)) < 1e-12
        and np.isfinite(float(e_p2))
        and np.isfinite(float(m_p2["dp_fs_norm"])) and float(m_p2["dp_fs_norm"]) > 0.0
        and np.isfinite(float(e_s3))
        and np.isfinite(float(m_s3["dp_fs_norm"]))
    )
    res["checks"]["coupled_v020_remediation"] = {
        "auto_proposal_lih": prop_lih,
        "z_max_lih": float(z_lih),
        "rc_lih_bohr": float(rc_lih),
        "prod_fs_cap": float(cfg_prod["fs_norm_constraint"]),
        "prod_lr": float(cfg_prod["recommended_lr"]),
        "cold_fs_cap": float(cfg_cold["fs_norm_constraint"]),
        "proj_minsr_step2_E": float(e_p2),
        "proj_minsr_step2_dp_fs": float(m_p2["dp_fs_norm"]),
        "spring_3ep_E": float(e_s3),
        "pass": bool(coupled_pass),
    }

    res["pass"] = all(c["pass"] for c in res["checks"].values())
    out_dir = ensure_out_dir(args.out_dir)
    write_json(out_dir / "verify.json", res)
    print("@@RESULT@@ " + json.dumps(res))
    if not res["pass"]:
        sys.exit(1)
    return res


# =============================================================================
# 3. Production-Width Precision Gate (`precision`)
# =============================================================================

def cmd_precision(args):
    arch = resolve_arch(args)
    modes = [
        ("float64_highest",    "float64",    "highest", None),
        ("mixed_fp32_highest", "mixed_fp32", "highest", None),
        ("mixed_fp32_tf32",    "mixed_fp32", "default", None),
        ("pure_fp32_highest",  "pure_fp32",  "highest", None),
    ]
    if getattr(args, "include_gram_tf32", False) and args.optimizer == "minsr":
        modes.insert(2, ("mixed_fp32_highest_gram_tf32", "mixed_fp32", "highest", "default"))
    n_w = int(args.n_walkers)
    mb = min(int(args.micro_batch), n_w)
    drift_steps = int(args.drift_steps)
    opt_name = args.optimizer
    cb = _resolve_coord_arg(args.coord_block)
    bloch_strategy = args.bloch_strategy
    donate_carry = bool(args.donate_carry)

    # Reference float64 spec & walkers
    gc.set_precision("highest")
    ref_spec = build_system_spec(
        args.system, n_walkers=n_w, mode="float64", arch=arch,
        seed=args.seed, mcmc_steps=args.mcmc_steps, a_bohr=args.a_bohr, rs=args.rs,
    )
    n_e = int(ref_spec["n_e"])
    n_params = gc.count_params(ref_spec["params"])
    r0 = ref_spec["walkers"][0]
    kv0 = jnp.repeat(ref_spec["kvecs_arr"], n_w, axis=0)

    el_ref_fn, lp_ref_fn, gr_ref_fn = gc.make_energy_fn(
        ref_spec, coord_block_size=cb, scan_dets=args.scan_dets,
        bloch_strategy=bloch_strategy,
    )
    el_ref = np.asarray(jax.block_until_ready(el_ref_fn(ref_spec["params"], r0, kv0)))
    lp_ref = np.asarray(jax.block_until_ready(lp_ref_fn(ref_spec["params"], r0, kv0)))
    gre_ref, gim_ref = gr_ref_fn(ref_spec["params"], r0, kv0)
    gre_ref_f = np.asarray(gc._flatten_batch_tree(jax.block_until_ready(gre_ref)), dtype=np.float64)
    gim_ref_f = np.asarray(gc._flatten_batch_tree(jax.block_until_ready(gim_ref)), dtype=np.float64)

    eff_opt_ref, step_kw_ref, _, rec_lr_ref, init_ss_ref, _ = _resolve_coupled_options(
        args, ref_spec, opt_override=opt_name, n_devices=1
    )
    eff_lr_ref = float(args.lr) if args.lr is not None else (float(rec_lr_ref) if rec_lr_ref is not None else 1e-2)
    # Reference trajectory always runs in exact float64 Jacobian & highest Gram precision
    ref_step_kw = dict(step_kw_ref)
    if eff_opt_ref == "minsr":
        ref_step_kw["minsr_jac_dtype"] = None
        ref_step_kw["minsr_gram_precision"] = None

    # Multi-step reference trajectory (float64)
    traj_ref = []
    if drift_steps > 0:
        step_ref = gc.make_vmc_step(
            ref_spec, micro_batch=mb, coord_block_size=cb,
            scan_dets=args.scan_dets,
            bloch_strategy=bloch_strategy, donate_carry=donate_carry,
            **ref_step_kw,
        )
        c_ref = gc.init_carry(ref_spec, step_size=init_ss_ref, optimizer=eff_opt_ref)
        for _ in range(drift_steps):
            c_ref, (em, vm) = step_ref(c_ref, jnp.asarray(eff_lr_ref, dtype=jnp.float64))
            traj_ref.append(float(em))

    rows = []
    for label, mode_str, prec, gram_override in modes:
        gc.set_precision(prec)
        spec_m = build_system_spec(
            args.system, n_walkers=n_w, mode=mode_str, arch=arch,
            seed=args.seed, mcmc_steps=args.mcmc_steps, a_bohr=args.a_bohr, rs=args.rs,
        )
        _, pdt = gc._spec_dtypes(spec_m)
        r_m = jnp.asarray(np.asarray(r0), dtype=pdt)
        kv_m = jnp.asarray(np.asarray(kv0), dtype=pdt)

        el_fn, lp_fn, gr_fn = gc.make_energy_fn(
            spec_m, coord_block_size=cb, scan_dets=args.scan_dets,
            bloch_strategy=bloch_strategy,
        )
        el_m = np.asarray(jax.block_until_ready(el_fn(spec_m["params"], r_m, kv_m)))
        lp_m = np.asarray(jax.block_until_ready(lp_fn(spec_m["params"], r_m, kv_m)))
        gre_m, gim_m = gr_fn(spec_m["params"], r_m, kv_m)
        gre_f = np.asarray(gc._flatten_batch_tree(jax.block_until_ready(gre_m)), dtype=np.float64)
        gim_f = np.asarray(gc._flatten_batch_tree(jax.block_until_ready(gim_m)), dtype=np.float64)

        d_el_re_per_e_mHa = float(np.max(np.abs(np.real(el_m - el_ref))) / n_e * 1e3)
        d_el_mean_per_e_mHa = float(abs(np.mean(np.real(el_m - el_ref))) / n_e * 1e3)
        d_lp = float(np.max(np.abs(lp_m - lp_ref)))
        rel_gre = float(np.linalg.norm(gre_f - gre_ref_f) / (np.linalg.norm(gre_ref_f) + 1e-30))
        rel_gim = float(np.linalg.norm(gim_f - gim_ref_f) / (np.linalg.norm(gim_ref_f) + 1e-30))

        eff_opt_m, step_kw_m, _, rec_lr_m, init_ss_m, _ = _resolve_coupled_options(
            args, spec_m, opt_override=opt_name, n_devices=1
        )
        eff_lr_m = float(args.lr) if args.lr is not None else (float(rec_lr_m) if rec_lr_m is not None else 1e-2)
        if eff_opt_m == "minsr":
            if label == "float64_highest":
                step_kw_m["minsr_jac_dtype"] = None
                step_kw_m["minsr_gram_precision"] = None
            elif gram_override is not None:
                step_kw_m["minsr_gram_precision"] = gram_override

        # Multi-step drift & timing
        traj_m = []
        ms_per_step = None
        if drift_steps > 0:
            step_m = gc.make_vmc_step(
                spec_m, micro_batch=mb, coord_block_size=cb,
                scan_dets=args.scan_dets,
                bloch_strategy=bloch_strategy, donate_carry=donate_carry,
                **step_kw_m,
            )
            c_m = gc.init_carry(spec_m, step_size=init_ss_m, optimizer=eff_opt_m)
            # Warmup compile on step 0, time steps 1..drift_steps-1
            c_m, (em0, _) = step_m(c_m, jnp.asarray(eff_lr_m, dtype=pdt))
            jax.block_until_ready(em0)
            traj_m.append(float(em0))
            if drift_steps > 1:
                t0 = time.perf_counter()
                for _ in range(drift_steps - 1):
                    c_m, (em, _) = step_m(c_m, jnp.asarray(eff_lr_m, dtype=pdt))
                    jax.block_until_ready(em)
                    traj_m.append(float(em))
                ms_per_step = (time.perf_counter() - t0) * 1e3 / (drift_steps - 1)

        final_drift_mHa = float(abs(traj_m[-1] - traj_ref[-1]) * 1e3) if drift_steps > 0 else None
        max_drift_mHa = float(np.max(np.abs(np.array(traj_m) - np.array(traj_ref))) * 1e3) if drift_steps > 0 else None
        single_step_pass = (
            np.isfinite(d_el_re_per_e_mHa) and (d_el_re_per_e_mHa < 0.05)
            and np.isfinite(rel_gre) and (rel_gre < 1e-4)
            and np.isfinite(rel_gim) and (rel_gim < 1e-4)
        )
        max_drift_lim = float(getattr(args, "max_drift_mha", 1.0))
        drift_pass = (
            np.isfinite(final_drift_mHa) and np.isfinite(max_drift_mHa) and (max_drift_mHa < max_drift_lim)
        ) if drift_steps > 0 else True
        gate_pass = bool(single_step_pass and drift_pass)

        rows.append({
            "mode": label,
            "dtype_mode": mode_str,
            "matmul_precision": prec,
            "optimizer": eff_opt_m,
            "coupled_regime": getattr(args, "coupled_regime", "none"),
            "effective_lr": eff_lr_m,
            "minsr_jac_dtype": step_kw_m.get("minsr_jac_dtype") if eff_opt_m == "minsr" else None,
            "minsr_gram_precision": step_kw_m.get("minsr_gram_precision") if eff_opt_m == "minsr" else None,
            "bloch_strategy": bloch_strategy,
            "system": args.system,
            "arch": args.arch,
            "n_e": n_e,
            "n_params": n_params,
            "n_walkers": n_w,
            "max_dE_per_e_mHa": d_el_re_per_e_mHa,
            "mean_dE_per_e_mHa": d_el_mean_per_e_mHa,
            "max_dlogpsi": d_lp,
            "rel_grad_re_l2": rel_gre,
            "rel_grad_im_l2": rel_gim,
            "drift_steps": drift_steps,
            "final_drift_mHa_per_e": final_drift_mHa,
            "max_drift_mHa_per_e": max_drift_mHa,
            "single_step_pass": bool(single_step_pass),
            "drift_pass": bool(drift_pass),
            "ms_per_step": ms_per_step,
            "gate_pass": bool(gate_pass),
        })
        gc.clear_caches()

    out = {"tag": "precision", "system": args.system, "arch": arch, "rows": rows}
    out_dir = ensure_out_dir(args.out_dir)
    write_json(out_dir / "precision.json", out)
    write_csv(out_dir / "precision.csv", rows)
    print("@@RESULT@@ " + json.dumps(out))
    return out


# =============================================================================
# 4. Optimizer VRAM & Throughput Scaling (`vram_scaling`)
# =============================================================================

def _run_vram_cell_subprocess(args, n_w, opt_name, tmp_dir):
    """Run one (n_w, opt_name) cell in an isolated child process to avoid BFC peak contamination."""
    import subprocess

    cmd = [
        sys.executable, str(Path(__file__).resolve()), "vram_scaling",
        "--out-dir", str(tmp_dir),
        "--system", str(args.system),
        "--arch", str(args.arch),
        "--mode", str(args.mode),
        "--precision", str(args.precision),
        "--coord-block", str(args.coord_block),
        "--bloch-strategy", str(args.bloch_strategy),
        "--a-bohr", str(args.a_bohr),
        "--rs", str(args.rs),
        "--seed", str(args.seed),
        "--walkers-list", str(n_w),
        "--optimizers", str(opt_name),
        "--micro-batch", str(args.micro_batch),
        "--mcmc-steps", str(args.mcmc_steps),
        "--n-steps", str(args.n_steps),
        "--lr", str(args.lr),
        "--coupled-regime", str(getattr(args, "coupled_regime", "none")),
        "--_vram-single-cell",
    ]
    if getattr(args, "xla_cache", ""):
        cmd += ["--xla-cache", str(args.xla_cache)]
    for opt_k, cli_k in [
        ("d1", "--d1"), ("d2", "--d2"), ("n_det", "--n-det"), ("n_layers", "--n-layers"),
        ("memory_budget_gb", "--memory-budget-gb"), ("mcmc_proposal", "--mcmc-proposal"),
        ("mcmc_aniso_ratio", "--mcmc-aniso-ratio"), ("mcmc_aniso_rc", "--mcmc-aniso-rc"),
        ("clip_mode", "--clip-mode"), ("fs_norm_constraint", "--fs-norm-constraint"),
        ("minsr_spring_mu", "--minsr-spring-mu"), ("minsr_jac_dtype", "--minsr-jac-dtype"),
        ("minsr_gram_precision", "--minsr-gram-precision"),
        ("momentum_beta", "--momentum-beta"), ("spring_epochs", "--spring-epochs"),
    ]:
        val = getattr(args, opt_k, None)
        if val is not None:
            cmd += [cli_k, str(val)]
    if getattr(args, "no_spin_split", False):
        cmd.append("--no-spin-split")
    cmd.append("--scan-dets" if args.scan_dets else "--no-scan-dets")
    if args.donate_carry:
        cmd.append("--donate-carry")
    if getattr(args, "no_coupling_guard", False):
        cmd.append("--no-coupling-guard")
    if args.compile_only:
        cmd.append("--compile-only")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    cell_json = Path(tmp_dir) / "vram_scaling.json"
    if cell_json.exists():
        data = json.loads(cell_json.read_text(encoding="utf-8"))
        if data.get("rows"):
            return data["rows"][0]
    err_tail = (proc.stderr or proc.stdout or f"returncode={proc.returncode}")[-300:]
    return {
        "system": args.system, "arch": args.arch, "mode": args.mode,
        "precision": args.precision, "optimizer": opt_name, "n_walkers": n_w,
        "status": "OOM" if is_oom_error(RuntimeError(err_tail)) else f"CRASH(rc={proc.returncode})",
        "error_msg": err_tail,
    }


def cmd_vram_scaling(args):
    arch = resolve_arch(args)
    gc.set_precision(args.precision)
    walkers_list = [int(x) for x in args.walkers_list.split(",") if x.strip()]
    optimizers = [x.strip() for x in args.optimizers.split(",") if x.strip()]
    cb = _resolve_coord_arg(args.coord_block)
    bloch_strategy = args.bloch_strategy
    donate_carry = bool(args.donate_carry)
    isolate = bool(getattr(args, "isolate_subprocesses", False)) and not bool(getattr(args, "_vram_single_cell", False))
    rows = []

    out_dir = ensure_out_dir(args.out_dir)
    for n_w in walkers_list:
        mb = min(int(args.micro_batch), n_w)
        if n_w % mb != 0:
            mb = math.gcd(n_w, mb)
        for opt_name in optimizers:
            if isolate:
                cell_dir = out_dir / f"_cell_nw{n_w}_{opt_name}"
                cell_dir.mkdir(parents=True, exist_ok=True)
                row = _run_vram_cell_subprocess(args, n_w, opt_name, cell_dir)
                rows.append(row)
                print(f"[vram_scaling:isolated] {args.system} N_w={n_w:4d} {opt_name:16s} -> {row['status']} | "
                      f"xla_temp={row.get('xla_temp_MB')} MB | peak_vram={row.get('peak_vram_MB')} MB | "
                      f"ms/step={row.get('ms_per_step')}")
                continue

            row = {
                "system": args.system,
                "arch": args.arch,
                "mode": args.mode,
                "precision": args.precision,
                "optimizer": opt_name,
                "n_walkers": n_w,
                "micro_batch": mb,
                "coord_block_arg": args.coord_block,
                "scan_dets": bool(args.scan_dets),
                "bloch_strategy": bloch_strategy,
                "donate_carry": donate_carry,
                "status": "OK",
            }
            try:
                gc.clear_caches()
                pygc.collect()
                reset_peak_mem()

                spec = build_system_spec(
                    args.system, n_walkers=n_w, mode=args.mode, arch=arch,
                    seed=args.seed, mcmc_steps=args.mcmc_steps, a_bohr=args.a_bohr, rs=args.rs,
                )
                n_e = int(spec["n_e"])
                n_params = gc.count_params(spec["params"])
                row["n_e"] = n_e
                row["n_params"] = n_params
                row["coord_block"] = gc._resolve_coord_block_size(3 * n_e, cb)
                row["theoretical_minsr_O_MB"] = float(2 * n_w * n_params * 8) / 1e6

                eff_opt, step_kw, _, _, init_ss, _ = _resolve_coupled_options(
                    args, spec, opt_override=opt_name, n_devices=1
                )
                row["coupled_regime"] = getattr(args, "coupled_regime", "none")
                row["mcmc_proposal"] = step_kw.get("mcmc_proposal", "isotropic")
                row["clip_mode"] = step_kw.get("clip_mode", "l2")
                row["minsr_spring_mu"] = step_kw.get("minsr_spring_mu", 0.0)
                row["minsr_jac_dtype"] = step_kw.get("minsr_jac_dtype") if eff_opt == "minsr" else None
                row["minsr_gram_precision"] = step_kw.get("minsr_gram_precision") if eff_opt == "minsr" else None
                row["spring_epochs"] = step_kw.get("spring_epochs", 1)
                _, pdt = gc._spec_dtypes(spec)
                jdt_bytes = 4 if (str(row["minsr_jac_dtype"]).lower() in ("float32", "fp32", "f32") or jnp.finfo(pdt).bits == 32) else 8
                row["theoretical_minsr_O_active_MB"] = float(2 * n_w * n_params * jdt_bytes) / 1e6

                step_fn = gc.make_vmc_step(
                    spec, micro_batch=mb, coord_block_size=cb,
                    scan_dets=args.scan_dets,
                    bloch_strategy=bloch_strategy, donate_carry=donate_carry,
                    **step_kw,
                )
                carry = gc.init_carry(spec, step_size=init_ss, optimizer=eff_opt)
                lr_arr = jnp.asarray(args.lr, dtype=pdt)

                t_c0 = time.perf_counter()
                compiled = step_fn.lower(carry, lr_arr).compile()
                compile_s = time.perf_counter() - t_c0
                mem_static = compiled_memory_mb(compiled)
                row.update({
                    "compile_s": compile_s,
                    "compile_peak_vram_MB": peak_vram_mb(),
                    "xla_temp_MB": mem_static["temp_MB"],
                    "xla_arg_MB": mem_static["arg_MB"],
                    "xla_out_MB": mem_static["out_MB"],
                })

                if not args.compile_only:
                    # Reset peak memory AFTER compile() so steady-state runtime VRAM excludes autotuner spikes
                    reset_peak_mem()
                    carry, (e0, _) = compiled(carry, lr_arr)
                    jax.block_until_ready(e0)
                    t0 = time.perf_counter()
                    for _ in range(int(args.n_steps)):
                        carry, (em, _) = compiled(carry, lr_arr)
                    jax.block_until_ready(em)
                    dt_s = time.perf_counter() - t0
                    ms_step = dt_s * 1e3 / max(int(args.n_steps), 1)
                    row["ms_per_step"] = ms_step
                    row["walkers_per_sec"] = n_w / (ms_step / 1e3)
                    row["peak_vram_MB"] = peak_vram_mb()
                    row["last_energy_per_e"] = float(em)
            except Exception as exc:
                row["status"] = "OOM" if is_oom_error(exc) else f"ERROR: {type(exc).__name__}"
                row["error_msg"] = str(exc)[:300]
            rows.append(row)
            print(f"[vram_scaling] {args.system} N_w={n_w:4d} {opt_name:16s} -> {row['status']} | "
                  f"xla_temp={row.get('xla_temp_MB')} MB | peak_vram={row.get('peak_vram_MB')} MB | "
                  f"ms/step={row.get('ms_per_step')}")

    out = {"tag": "vram_scaling", "system": args.system, "arch": arch, "rows": rows}
    write_json(out_dir / "vram_scaling.json", out)
    write_csv(out_dir / "vram_scaling.csv", rows)
    print("@@RESULT@@ " + json.dumps(out))
    return out


# =============================================================================
# 5. Apples-to-Apples Official `folx` & JAX Nested Autodiff Comparison
# =============================================================================

def _make_folx_ke_fn(params, kv, L, n_e, n_up, atoms, charges, tdt, pdt, sparsity_threshold=6):
    """Wrap exact `ref_log_psi_complex` into a single-pass official `folx.forward_laplacian`."""
    n_e = int(n_e)

    def log_psi_re_im_flat(x_flat):
        r = x_flat.reshape(n_e, 3)
        lp = gc.ref_log_psi_complex(
            params, r, kv, kv, L, n_up, atoms=atoms,
            trunk_dtype=tdt, phys_dtype=pdt, charges=charges,
        )
        return jnp.real(lp), jnp.imag(lp)

    fl_re_im = folx.forward_laplacian(log_psi_re_im_flat, sparsity_threshold=sparsity_threshold)

    def ke_folx(r):
        x = r.reshape(-1)
        res_re, res_im = fl_re_im(x)
        # folx ForwardLaplacianResult exposes .laplacian and .jacobian (dense_array)
        lap_re = res_re.laplacian
        lap_im = res_im.laplacian
        g_re = res_re.jacobian.dense_array if hasattr(res_re.jacobian, "dense_array") else res_re.jacobian
        g_im = res_im.jacobian.dense_array if hasattr(res_im.jacobian, "dense_array") else res_im.jacobian
        t_re = -0.5 * (lap_re + jnp.sum(g_re ** 2 - g_im ** 2))
        t_im = -0.5 * (lap_im + 2.0 * jnp.sum(g_re * g_im))
        return (t_re + 1j * t_im).astype(gc.cplx_of(pdt))

    return ke_folx


def _make_jax_autodiff_ke_fn(params, kv, L, n_e, n_up, atoms, charges, tdt, pdt):
    """Standard JAX nested autodiff Laplacian baseline via lax.scan over 3*N_e JVP basis vectors."""
    n_e = int(n_e)
    dim = 3 * n_e

    def log_psi_re_im_flat(x_flat):
        r = x_flat.reshape(n_e, 3)
        lp = gc.ref_log_psi_complex(
            params, r, kv, kv, L, n_up, atoms=atoms,
            trunk_dtype=tdt, phys_dtype=pdt, charges=charges,
        )
        return jnp.real(lp), jnp.imag(lp)

    grad_re_fn = jax.grad(lambda x: log_psi_re_im_flat(x)[0])
    grad_im_fn = jax.grad(lambda x: log_psi_re_im_flat(x)[1])

    def ke_autodiff(r):
        x = r.reshape(-1)
        g_re = grad_re_fn(x)
        g_im = grad_im_fn(x)
        eye = jnp.eye(dim, dtype=x.dtype)

        def body(acc, e_i):
            lap_r, lap_i = acc
            _, hvp_r = jax.jvp(grad_re_fn, (x,), (e_i,))
            _, hvp_i = jax.jvp(grad_im_fn, (x,), (e_i,))
            return (lap_r + jnp.dot(e_i, hvp_r), lap_i + jnp.dot(e_i, hvp_i)), None

        (lap_re, lap_im), _ = jax.lax.scan(
            body, (jnp.zeros((), dtype=pdt), jnp.zeros((), dtype=pdt)), eye
        )
        t_re = -0.5 * (lap_re + jnp.sum(g_re ** 2 - g_im ** 2))
        t_im = -0.5 * (lap_im + 2.0 * jnp.sum(g_re * g_im))
        return (t_re + 1j * t_im).astype(gc.cplx_of(pdt))

    return ke_autodiff


def cmd_folx_compare(args):
    arch = resolve_arch(args)
    gc.set_precision(args.precision)
    n_w = int(args.n_walkers)
    mb = min(int(args.micro_batch), n_w)
    if n_w % mb != 0:
        mb = math.gcd(n_w, mb)
    cb = _resolve_coord_arg(args.coord_block)
    bloch_strategy = args.bloch_strategy

    spec = build_system_spec(
        args.system, n_walkers=n_w, mode=args.mode, arch=arch,
        seed=args.seed, mcmc_steps=0, a_bohr=args.a_bohr, rs=args.rs,
    )
    p = spec["params"]
    r_all = spec["walkers"][0]
    kv = spec["kvecs_arr"][0]
    L = gc._spec_lattice(spec)
    atoms, charges, ew = spec["atoms"], spec.get("charges"), spec["ewald"]
    n_e, n_up = int(spec["n_e"]), int(spec["n_up"])
    tdt, pdt = gc._spec_dtypes(spec)
    n_params = gc.count_params(p)

    def pe_one(rr):
        return gc._potential_energy(rr, atoms, ew, charges=charges)

    def run_microbatched(el_single_fn, batch_size):
        n_chunks = n_w // batch_size

        @jax.jit
        def eval_all(r_in):
            rc = r_in.reshape(n_chunks, batch_size, n_e, 3)
            def chunk_fn(_, rb):
                vals = jax.vmap(el_single_fn)(rb)
                return None, vals
            _, out_c = jax.lax.scan(chunk_fn, None, rc)
            return out_c.reshape(-1)
        return eval_all

    # 1. Ours (fused shared-geometry E_L = analytic Forward Laplacian + hoisted Ewald)
    el_fused_fn = gc._make_fused_local_energy_fn(
        spec, coord_block_size=cb, scan_dets=args.scan_dets,
        bloch_strategy=bloch_strategy,
    )
    el_ours = lambda rr: el_fused_fn(p, rr, kv)

    methods = [
        ("ours_analytic_fl_mb", lambda: run_microbatched(el_ours, mb), mb),
    ]
    if HAS_FOLX:
        ke_folx = _make_folx_ke_fn(p, kv, L, n_e, n_up, atoms, charges, tdt, pdt,
                                   sparsity_threshold=args.folx_sparsity)
        if not (getattr(args, "skip_folx_unbatched", False) or os.environ.get("A100_SKIP_FOLX_UNBATCHED")):
            methods.append(("official_folx_unbatched", lambda: run_microbatched(lambda rr: ke_folx(rr) + pe_one(rr), n_w), n_w))
        if mb < n_w:
            methods.append(("official_folx_microbatched", lambda: run_microbatched(lambda rr: ke_folx(rr) + pe_one(rr), mb), mb))
    if not args.skip_autodiff:
        ke_ad = _make_jax_autodiff_ke_fn(p, kv, L, n_e, n_up, atoms, charges, tdt, pdt)
        methods.append(("jax_nested_autodiff_mb", lambda: run_microbatched(lambda rr: ke_ad(rr) + pe_one(rr), mb), mb))

    rows = []
    ref_el = None

    if not HAS_FOLX:
        rows.append({
            "method": "official_folx",
            "status": "NOT_INSTALLED",
            "note": "Install on GPU node via `pip install folx` to enable direct official folx comparison.",
            "system": args.system, "arch": args.arch, "n_e": n_e, "n_walkers": n_w,
        })

    for m_name, fn_builder, m_bs in methods:
        row = {
            "method": m_name, "system": args.system, "arch": args.arch,
            "mode": args.mode, "precision": args.precision,
            "bloch_strategy": bloch_strategy,
            "folx_sparsity": int(args.folx_sparsity),
            "n_e": n_e, "n_params": n_params, "n_walkers": n_w,
            "micro_batch": m_bs, "status": "OK",
        }
        try:
            gc.clear_caches()
            pygc.collect()
            reset_peak_mem()
            fn = fn_builder()
            t_c0 = time.perf_counter()
            compiled = fn.lower(r_all).compile()
            row["compile_s"] = time.perf_counter() - t_c0
            row["compile_peak_vram_MB"] = peak_vram_mb()
            mem_st = compiled_memory_mb(compiled)
            row["xla_temp_MB"] = mem_st["temp_MB"]

            # Warmup + capture E_L for parity (reset peak mem after compile to isolate runtime VRAM)
            reset_peak_mem()
            el_val = np.asarray(jax.block_until_ready(compiled(r_all)))
            if ref_el is None:
                ref_el = el_val
                row["max_abs_dE_vs_ours_Ha"] = 0.0
                row["parity_pass"] = True
            else:
                d_e = float(np.max(np.abs(el_val - ref_el)))
                row["max_abs_dE_vs_ours_Ha"] = d_e
                tol = 1e-10 if args.mode == "float64" else 1e-3
                row["parity_pass"] = bool(d_e < tol)

            t0 = time.perf_counter()
            for _ in range(int(args.n_reps)):
                out_el = compiled(r_all)
            jax.block_until_ready(out_el)
            ms_eval = (time.perf_counter() - t0) * 1e3 / max(int(args.n_reps), 1)
            row["ms_per_eval"] = ms_eval
            row["walkers_per_sec"] = n_w / (ms_eval / 1e3)
            row["peak_vram_MB"] = peak_vram_mb()
        except Exception as exc:
            row["status"] = "OOM" if is_oom_error(exc) else f"ERROR: {type(exc).__name__}"
            row["error_msg"] = str(exc)[:300]
        rows.append(row)
        print(f"[folx_compare] {m_name:28s} -> {row['status']} | "
              f"xla_temp={row.get('xla_temp_MB')} MB | peak_vram={row.get('peak_vram_MB')} MB | "
              f"ms/eval={row.get('ms_per_eval')} | dE={row.get('max_abs_dE_vs_ours_Ha')}")

    # Compute speedups relative to ours
    ours_ms = next((r.get("ms_per_eval") for r in rows if r["method"] == "ours_analytic_fl_mb" and r["status"] == "OK"), None)
    if ours_ms:
        for r in rows:
            if r.get("ms_per_eval"):
                r["ours_speedup_over_method"] = float(r["ms_per_eval"] / ours_ms)

    out = {"tag": "folx_compare", "folx_available": HAS_FOLX, "folx_version": FOLX_VERSION, "rows": rows}
    out_dir = ensure_out_dir(args.out_dir)
    write_json(out_dir / "folx_compare.json", out)
    write_csv(out_dir / "folx_compare.csv", rows)
    print("@@RESULT@@ " + json.dumps(out))
    return out


# =============================================================================
# 5b. GPU Kernel Ablation (`kernel_ablation`): Left-Tiled + scan_dets vs Unblocked vs Paper Ref
# =============================================================================

def cmd_kernel_ablation(args):
    """Compare E_L (and optional MCMC/Pass-2 VJP) across Bloch strategies and archived paper reference."""
    arch = resolve_arch(args)
    gc.set_precision(args.precision)
    n_w = int(args.n_walkers)
    mb = min(int(args.micro_batch), n_w)
    if n_w % mb != 0:
        mb = math.gcd(n_w, mb)
    cb = _resolve_coord_arg(args.coord_block)
    compile_only = bool(getattr(args, "compile_only", False))

    try:
        import paper_ref_baseline as gc_ref
        has_paper_ref = True
    except Exception:
        gc_ref = None
        has_paper_ref = False

    spec = build_system_spec(
        args.system, n_walkers=n_w, mode=args.mode, arch=arch,
        seed=args.seed, mcmc_steps=0, a_bohr=args.a_bohr, rs=args.rs,
        envelope_type="shared" if has_paper_ref else None,
        heg_trans_inv=False if has_paper_ref else None,
    )
    p = spec["params"]
    r_all = spec["walkers"][0]
    kv = spec["kvecs_arr"][0]
    L = gc._spec_lattice(spec)
    atoms, charges = spec["atoms"], spec.get("charges")
    n_e, n_up = int(spec["n_e"]), int(spec["n_up"])
    tdt, pdt = gc._spec_dtypes(spec)
    n_params = gc.count_params(p)
    n_chunks = n_w // mb

    def _wrap_mb(el_single):
        @jax.jit
        def eval_all(r_in):
            rc = r_in.reshape(n_chunks, mb, n_e, 3)
            _, out_c = jax.lax.scan(lambda _, rb: (None, jax.vmap(el_single)(rb)), None, rc)
            return out_c.reshape(-1)
        return eval_all

    variants = [
        ("left_tiled_scan_dets", gc, "left_tiled", True, cb),
        ("left_tiled_noscan",    gc, "left_tiled", False, cb),
        ("unblocked",            gc, "unblocked",  False, cb),
    ]
    if has_paper_ref:
        ref_cb = 16 if cb is None else cb
        variants.append(("paper_ref_scan_dets", gc_ref, "legacy_paper_ref", True, ref_cb))
        variants.append(("paper_ref_noscan",    gc_ref, "legacy_paper_ref", False, ref_cb))

    rows = []
    vals_by_variant = {}
    for v_name, mod, strat, sd, v_cb in variants:
        row = {
            "variant": v_name,
            "system": args.system,
            "arch": args.arch,
            "mode": args.mode,
            "precision": args.precision,
            "bloch_strategy": strat,
            "scan_dets": bool(sd),
            "coord_block": gc._resolve_coord_block_size(3 * n_e, v_cb) if mod is gc else int(v_cb),
            "n_e": n_e,
            "n_params": n_params,
            "n_walkers": n_w,
            "micro_batch": mb,
            "status": "OK",
        }
        try:
            gc.clear_caches()
            pygc.collect()
            reset_peak_mem()
            if mod is gc:
                el_one = gc._make_fused_local_energy_fn(
                    spec, coord_block_size=v_cb, scan_dets=sd, bloch_strategy=strat
                )
                fn = _wrap_mb(lambda rr, _f=el_one: _f(p, rr, kv))
            else:
                if hasattr(gc_ref, "_make_fused_local_energy_fn"):
                    el_one = gc_ref._make_fused_local_energy_fn(
                        spec, coord_block_size=v_cb, scan_dets=sd
                    )
                else:
                    # Compat fallback for frozen paper_ref_baseline lacking private fused factory
                    _ref_n_up = int(spec["n_up"])
                    _ref_L = gc_ref._spec_lattice(spec)
                    _ref_at, _ref_ch, _ref_ew = spec["atoms"], spec.get("charges"), spec["ewald"]
                    _ref_tdt, _ref_pdt = gc_ref._spec_dtypes(spec)

                    def el_one(_pp, _rr, _kv, _cb=v_cb, _sd=sd):
                        _pe = gc_ref._potential_energy(_rr, _ref_at, _ref_ew, charges=_ref_ch)
                        _ke = gc_ref.analytical_ke(
                            _pp, _rr, _kv, _kv, _ref_L, _ref_n_up, atoms=_ref_at, charges=_ref_ch,
                            trunk_dtype=_ref_tdt, phys_dtype=_ref_pdt,
                            coord_block_size=_cb, scan_dets=_sd,
                        )
                        return _ke + _pe
                fn = _wrap_mb(lambda rr, _f=el_one: _f(p, rr, kv))

            t_c0 = time.perf_counter()
            compiled = fn.lower(r_all).compile()
            row["compile_s"] = time.perf_counter() - t_c0
            row["compile_peak_vram_MB"] = peak_vram_mb()
            mem_st = compiled_memory_mb(compiled)
            row["xla_temp_MB"] = mem_st["temp_MB"]
            row["xla_arg_MB"] = mem_st["arg_MB"]
            row["xla_out_MB"] = mem_st["out_MB"]

            if not compile_only:
                reset_peak_mem()
                el_val = np.asarray(jax.block_until_ready(compiled(r_all)))
                vals_by_variant[v_name] = el_val
                times = []
                for _ in range(int(args.n_reps)):
                    t0 = time.perf_counter()
                    out_el = compiled(r_all)
                    jax.block_until_ready(out_el)
                    times.append((time.perf_counter() - t0) * 1e3)
                ms_med = float(np.median(times))
                row["ms_per_eval"] = ms_med
                row["walkers_per_sec"] = n_w / (ms_med / 1e3)
                row["peak_vram_MB"] = peak_vram_mb()
        except Exception as exc:
            row["status"] = "OOM" if is_oom_error(exc) else f"ERROR: {type(exc).__name__}"
            row["error_msg"] = str(exc)[:300]
        rows.append(row)
        print(f"[kernel_ablation] {v_name:22s} -> {row['status']} | "
              f"xla_temp={row.get('xla_temp_MB')} MB | peak_vram={row.get('peak_vram_MB')} MB | "
              f"ms/eval={row.get('ms_per_eval')}")

    # Compute speedups and numerical parity against paper_ref (or unblocked if paper_ref absent)
    ref_key = "paper_ref_noscan" if "paper_ref_noscan" in vals_by_variant else (
        "paper_ref_scan_dets" if "paper_ref_scan_dets" in vals_by_variant else "unblocked"
    )
    ref_val = vals_by_variant.get(ref_key)
    ref_ms = next((r.get("ms_per_eval") for r in rows if r["variant"] == ref_key and r["status"] == "OK"), None)
    unb_ms = next((r.get("ms_per_eval") for r in rows if r["variant"] == "unblocked" and r["status"] == "OK"), None)
    for r in rows:
        vn = r["variant"]
        if ref_ms and r.get("ms_per_eval"):
            r["speedup_vs_ref"] = float(ref_ms / r["ms_per_eval"])
        if unb_ms and r.get("ms_per_eval"):
            r["speedup_vs_unblocked"] = float(unb_ms / r["ms_per_eval"])
        if ref_val is not None and vn in vals_by_variant:
            diff = np.abs(vals_by_variant[vn] - ref_val)
            denom = np.maximum(np.abs(ref_val), 1.0)
            r["max_abs_dE_vs_ref_Ha"] = float(np.max(diff))
            r["max_rel_err_vs_ref"] = float(np.max(diff / denom))

    # Optional MCMC forward + Pass-2 VJP shared-geometry comparison vs paper_ref_baseline
    aux_rows = []
    if has_paper_ref and not getattr(args, "skip_aux_kernels", False):
        kv_batch = jnp.broadcast_to(kv[None, ...], (n_w, kv.shape[0], 3))
        for k_name, fn_new, fn_old in [
            (
                "log_psi_forward_mcmc",
                jax.jit(jax.vmap(lambda rr, kk: gc.ref_log_psi_complex(
                    p, rr, kk, kk, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt, phys_dtype=pdt
                ))),
                jax.jit(jax.vmap(lambda rr, kk: gc_ref.ref_log_psi_complex(
                    p, rr, kk, kk, L, n_up, atoms=atoms, charges=charges, trunk_dtype=tdt, phys_dtype=pdt
                ))),
            ),
            (
                "pass2_re_im_vjp",
                jax.jit(jax.vmap(lambda rr, kk: gc._log_psi_re_im_grads_single(
                    p, rr, kk, L, n_up, atoms, tdt, pdt, charges=charges
                ))),
                jax.jit(jax.vmap(lambda rr, kk: gc_ref._log_psi_re_im_grads_single(
                    p, rr, kk, L, n_up, atoms, tdt, pdt, charges=charges
                ))),
            ),
        ]:
            aux = {"kernel": k_name, "system": args.system, "arch": args.arch, "mode": args.mode, "n_walkers": n_w}
            try:
                c_new = fn_new.lower(r_all, kv_batch).compile()
                c_old = fn_old.lower(r_all, kv_batch).compile()
                aux["xla_temp_new_MB"] = compiled_memory_mb(c_new)["temp_MB"]
                aux["xla_temp_ref_MB"] = compiled_memory_mb(c_old)["temp_MB"]
                if not compile_only:
                    o_new = jax.block_until_ready(c_new(r_all, kv_batch))
                    o_old = jax.block_until_ready(c_old(r_all, kv_batch))
                    t_new, t_old = [], []
                    for _ in range(int(args.n_reps)):
                        t0 = time.perf_counter()
                        jax.block_until_ready(c_new(r_all, kv_batch))
                        t_new.append((time.perf_counter() - t0) * 1e3)
                        t0 = time.perf_counter()
                        jax.block_until_ready(c_old(r_all, kv_batch))
                        t_old.append((time.perf_counter() - t0) * 1e3)
                    ms_new = float(np.median(t_new))
                    ms_old = float(np.median(t_old))
                    aux["ms_new"] = ms_new
                    aux["ms_ref"] = ms_old
                    aux["speedup_vs_ref"] = float(ms_old / ms_new) if ms_new > 0 else None
                    leaves_n = jax.tree_util.tree_leaves(o_new)
                    leaves_o = jax.tree_util.tree_leaves(o_old)
                    aux["max_abs_diff"] = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(leaves_n, leaves_o))
                aux["status"] = "OK"
            except Exception as exc:
                aux["status"] = f"ERROR: {type(exc).__name__}"
                aux["error_msg"] = str(exc)[:300]
            aux_rows.append(aux)
            print(f"[kernel_ablation:{k_name}] new={aux.get('ms_new')} ms vs ref={aux.get('ms_ref')} ms | "
                  f"speedup={aux.get('speedup_vs_ref')} | max_diff={aux.get('max_abs_diff')}")

    out = {
        "tag": "kernel_ablation",
        "system": args.system,
        "arch": arch,
        "has_paper_ref": has_paper_ref,
        "rows": rows,
        "aux_kernels": aux_rows,
    }
    out_dir = ensure_out_dir(args.out_dir)
    write_json(out_dir / "kernel_ablation.json", out)
    write_csv(out_dir / "kernel_ablation.csv", rows)
    if aux_rows:
        write_csv(out_dir / "kernel_ablation_aux.csv", aux_rows)
    print("@@RESULT@@ " + json.dumps(out))
    return out


# =============================================================================
# 6. Production VMC Training + Flyvbjerg-Petersen Reblocking + Birch-Murnaghan EOS
# =============================================================================

def fit_birch_murnaghan_3rd(volumes, energies):
    """Fit 3rd-order Birch-Murnaghan EOS E(V) via nonlinear least squares.

    volumes  : array of volumes per formula unit in Bohr^3
    energies : array of energies per formula unit in Hartree
    Returns dict with E0_Ha, V0_bohr3, B0_GPa, Bp, rmse_mHa.
    """
    from scipy.optimize import least_squares

    V = np.asarray(volumes, dtype=np.float64)
    E = np.asarray(energies, dtype=np.float64)
    idx_min = int(np.argmin(E))
    V0_init = float(V[idx_min])
    E0_init = float(E[idx_min])
    # Rough quadratic estimate for B0 = V0 * E''(V0)
    poly = np.polyfit(V, E, 2)
    B0_init = max(float(2.0 * poly[0] * V0_init), 1e-4)

    def bm_energy(V_arr, E0, V0, B0, Bp):
        eta = (V0 / V_arr) ** (2.0 / 3.0) - 1.0
        return E0 + (9.0 * V0 * B0 / 16.0) * ((eta ** 3) * Bp + (eta ** 2) * (6.0 - 4.0 * (V0 / V_arr) ** (2.0 / 3.0)))

    def resid(theta):
        return bm_energy(V, theta[0], theta[1], theta[2], theta[3]) - E

    sol = least_squares(resid, x0=[E0_init, V0_init, B0_init, 4.0],
                        bounds=([-np.inf, 0.5 * V.min(), 1e-6, 1.0], [np.inf, 1.5 * V.max(), 10.0, 12.0]))
    E0, V0, B0_au, Bp = [float(x) for x in sol.x]
    # 1 Hartree / Bohr^3 = 29421.0156965 GPa
    HA_BOHR3_TO_GPA = 29421.0156965
    pred = bm_energy(V, E0, V0, B0_au, Bp)
    rmse_mHa = float(np.sqrt(np.mean((pred - E) ** 2)) * 1e3)
    return {
        "E0_Ha_per_FU": E0,
        "V0_bohr3_per_FU": V0,
        "B0_au": B0_au,
        "B0_GPa": B0_au * HA_BOHR3_TO_GPA,
        "B_prime": Bp,
        "rmse_mHa_per_FU": rmse_mHa,
    }


def _save_checkpoint(ckpt_path, params, walkers, step, meta):
    flat_p = {f"p__{k}": np.asarray(v) for k, v in params.items()}
    flat_p["walkers"] = np.asarray(walkers)
    flat_p["step"] = np.asarray(int(step), dtype=np.int64)
    flat_p["meta_json"] = np.asarray(json.dumps(meta))
    np.savez(ckpt_path, **flat_p)


def _run_single_train(args, a_bohr_val, run_tag):
    arch = resolve_arch(args)
    gc.set_precision(args.precision)
    out_dir = ensure_out_dir(args.out_dir)
    n_w = int(args.n_walkers)
    mb = min(int(args.micro_batch), n_w)
    if n_w % mb != 0:
        mb = math.gcd(n_w, mb)
    cb = _resolve_coord_arg(args.coord_block)
    bloch_strategy = args.bloch_strategy
    donate_carry = bool(args.donate_carry)

    spec = build_system_spec(
        args.system, n_walkers=n_w, mode=args.mode, arch=arch,
        n_twists=int(args.n_twists), seed=int(args.seed),
        mcmc_steps=int(args.mcmc_steps), a_bohr=a_bohr_val, rs=args.rs,
        n_real=args.n_real, n_rec=args.n_rec,
    )
    n_e = int(spec["n_e"])
    n_params = gc.count_params(spec["params"])
    _, pdt = gc._spec_dtypes(spec)

    eff_opt, step_kw, burnin_kw, rec_lr, init_ss, coupled_cfg = _resolve_coupled_options(
        args, spec, opt_override=args.optimizer, n_devices=1
    )
    eff_lr = float(args.lr) if args.lr is not None else (float(rec_lr) if rec_lr is not None else 2e-2)
    eff_burnin = int(args.burnin_steps) if args.burnin_steps is not None else int(burnin_kw["burnin_steps"])
    eff_prop = step_kw.get("mcmc_proposal", "isotropic")
    eff_aniso_ratio = float(step_kw.get("mcmc_aniso_ratio", 3.2))
    eff_aniso_rc = step_kw.get("mcmc_aniso_rc", None)

    if coupled_cfg is not None:
        print(f"[train:{run_tag}] coupled_regime={args.coupled_regime} -> {coupled_cfg['rationale']}")

    # 1. MCMC Burn-in (adaptive step size preserved for carry)
    burnin_fn = gc.make_burnin_fn(
        spec, micro_batch=mb, burnin_steps=eff_burnin,
        step_size=init_ss, proposal=eff_prop,
        aniso_ratio=eff_aniso_ratio, aniso_rc=eff_aniso_rc,
        aniso_z_thresh=float(burnin_kw.get("aniso_z_thresh", 1.5)),
        adapt_every=int(burnin_kw.get("adapt_every", 5)),
        adapt_factor=float(burnin_kw.get("adapt_factor", 1.02)),
        return_step_size=True,
    )
    t_b0 = time.perf_counter()
    w_burned, ss_burned, burnin_acc = burnin_fn(
        spec["params"], spec["walkers"], jax.random.PRNGKey(int(args.seed) + 500)
    )
    jax.block_until_ready(w_burned)
    burnin_s = time.perf_counter() - t_b0
    ss_burned_mean = float(jnp.mean(ss_burned))

    spec["walkers"] = w_burned
    carry = gc.init_carry(spec, step_size=ss_burned_mean, optimizer=eff_opt)
    carry = (carry[0], carry[1], carry[2], ss_burned.astype(pdt), carry[4])

    if eff_opt == "streaming_kfac":
        step_kw.setdefault("kfac_damping", float(args.damping))
    elif eff_opt == "streaming_spring":
        step_kw.setdefault("spring_damping", float(args.damping))
    elif eff_opt == "streaming_cgsr":
        step_kw.setdefault("cg_damping", float(args.damping))

    step_fn = gc.make_vmc_step(
        spec, micro_batch=mb, coord_block_size=cb,
        scan_dets=bool(args.scan_dets),
        bloch_strategy=bloch_strategy, donate_carry=donate_carry,
        return_metrics=True, **step_kw,
    )

    reset_peak_mem()
    traj_rows = []
    t_train0 = time.perf_counter()
    n_steps = int(args.steps)
    decay = max(float(args.lr_decay_steps), 1.0)

    for st in range(1, n_steps + 1):
        lr_cur = eff_lr / (1.0 + (st - 1) / decay)
        ts0 = time.perf_counter()
        carry, (em, vm, met) = step_fn(carry, jnp.asarray(lr_cur, dtype=pdt))
        jax.block_until_ready(em)
        dt_ms = (time.perf_counter() - ts0) * 1e3
        e_val = float(em)
        v_val = float(vm)
        row = {
            "step": st, "lr": lr_cur,
            "energy_per_e_Ha": e_val,
            "variance_per_e_Ha2": v_val,
            "energy_total_Ha": e_val * n_e,
            "acc_mean": float(met["acc_mean"]),
            "ss_mean": float(met["ss_mean"]),
            "dp_l2_norm": float(met["dp_l2_norm"]),
            "dp_fs_norm": float(met["dp_fs_norm"]),
            "clip_scale": float(met["clip_scale"]),
            "was_clipped": float(met["was_clipped"]),
            "ms_step": dt_ms,
        }
        if "n_formula_units" in spec:
            row["energy_per_FU_Ha"] = e_val * n_e / spec["n_formula_units"]
        traj_rows.append(row)

        if st == 1 or st % max(int(args.log_every), 1) == 0 or st == n_steps:
            fu_str = f" | E/FU={row['energy_per_FU_Ha']:.6f} Ha" if "energy_per_FU_Ha" in row else ""
            print(
                f"[train:{run_tag}] step {st:5d}/{n_steps} | E/e={e_val:.6f} Ha | Var/e={v_val:.4f}"
                f"{fu_str} | dp_FS={row['dp_fs_norm']:.3f} | clip={row['clip_scale']:.3f} | {dt_ms:.1f} ms"
            )

        if args.save_every > 0 and (st % int(args.save_every) == 0 or st == n_steps):
            _save_checkpoint(
                out_dir / f"ckpt_{run_tag}_step{st}.npz",
                carry[0], carry[2], st,
                {
                    "system": args.system, "a_bohr": a_bohr_val,
                    "optimizer": eff_opt, "coupled_regime": args.coupled_regime,
                    "mcmc_proposal": eff_prop, "clip_mode": step_kw.get("clip_mode", "l2"),
                    "arch": arch,
                },
            )

    train_s = time.perf_counter() - t_train0
    peak_mb = peak_vram_mb()

    # 2. Frozen-parameter unbiased inference + Flyvbjerg-Petersen reblocking
    infer_steps = int(args.infer_steps)
    fp_stats = None
    infer_series = []
    if infer_steps > 0:
        p_frozen, _, w_cur, ss_cur, rng_cur = carry
        L = gc._spec_lattice(spec)
        atoms, charges, ew = spec["atoms"], spec.get("charges"), spec["ewald"]
        n_up = int(spec["n_up"])
        tdt, _ = gc._spec_dtypes(spec)
        kvecs_up_arr, kvecs_dn_arr = gc._spec_kvecs(spec)
        n_tw = int(spec["n_twists"])

        log_psi_tw = lambda pp, rr, kv: gc.ref_log_psi_complex(
            pp, rr, kv[0], kv[1], L, n_up, atoms=atoms, trunk_dtype=tdt, phys_dtype=pdt, charges=charges
        )
        mcmc_tw = gc.make_mcmc_fn(
            log_psi_tw, L, n_w, max(int(args.mcmc_steps), 4), dtype=pdt, micro_batch=mb,
            proposal=eff_prop, atoms=atoms, charges=charges,
            aniso_ratio=eff_aniso_ratio, aniso_rc=eff_aniso_rc,
            adapt_step_size=False,
        )
        el_batch_fn, _, _ = gc.make_energy_fn(
            spec, coord_block_size=cb, scan_dets=bool(args.scan_dets), bloch_strategy=bloch_strategy
        )
        ku_flat = jnp.repeat(kvecs_up_arr, n_w, axis=0)
        kd_flat = jnp.repeat(kvecs_dn_arr, n_w, axis=0)
        n_chunks = (n_tw * n_w) // mb

        @jax.jit
        def infer_one_step(w_in, ss_in, rng_in):
            rng_in, k_m = jax.random.split(rng_in)
            w_next, ss_next, _ = jax.vmap(mcmc_tw, in_axes=(None, 0, (0, 0), 0, 0))(
                p_frozen, w_in, (kvecs_up_arr, kvecs_dn_arr), ss_in, jax.random.split(k_m, n_tw)
            )
            r_c = w_next.reshape(n_chunks, mb, n_e, 3)
            ku_c = ku_flat.reshape(n_chunks, mb, kvecs_up_arr.shape[1], 3)
            kd_c = kd_flat.reshape(n_chunks, mb, kvecs_dn_arr.shape[1], 3)
            _, el_c = jax.lax.scan(
                lambda _, inp: (None, el_batch_fn(p_frozen, inp[0], inp[1], inp[2])),
                None, (r_c, ku_c, kd_c),
            )
            el_re = jnp.real(el_c.reshape(-1)).astype(pdt)
            return w_next, ss_next, rng_in, jnp.mean(el_re) / n_e, jnp.var(el_re) / n_e

        for _ in range(infer_steps):
            w_cur, ss_cur, rng_cur, em_i, vm_i = infer_one_step(w_cur, ss_cur, rng_cur)
            infer_series.append(float(em_i))

        fp_stats = gc.flyvbjerg_petersen_reblock(infer_series)
        if "n_formula_units" in spec:
            scale_fu = n_e / spec["n_formula_units"]
            fp_stats["mean_per_FU_Ha"] = fp_stats["mean"] * scale_fu
            fp_stats["optimal_se_per_FU_Ha"] = fp_stats["optimal_se"] * scale_fu

    write_csv(out_dir / f"traj_{run_tag}.csv", traj_rows)
    summary = {
        "run_tag": run_tag,
        "system": args.system,
        "a_bohr": float(a_bohr_val) if args.system.lower().startswith("lih-") else None,
        "vol_per_FU_bohr3": (float(spec["ewald"]["vol"]) / spec["n_formula_units"]) if "n_formula_units" in spec else None,
        "n_e": n_e,
        "n_params": n_params,
        "n_walkers": n_w,
        "n_twists": int(spec["n_twists"]),
        "optimizer": eff_opt,
        "coupled_regime": args.coupled_regime,
        "mcmc_proposal": eff_prop,
        "clip_mode": step_kw.get("clip_mode", "l2"),
        "fs_norm_constraint": step_kw.get("fs_norm_constraint", None),
        "minsr_spring_mu": step_kw.get("minsr_spring_mu", 0.0),
        "effective_lr": eff_lr,
        "burnin_steps": eff_burnin,
        "burnin_step_size": ss_burned_mean,
        "mode": args.mode,
        "precision": args.precision,
        "bloch_strategy": bloch_strategy,
        "donate_carry": donate_carry,
        "coord_block": gc._resolve_coord_block_size(3 * n_e, cb),
        "arch": arch,
        "steps": n_steps,
        "burnin_s": burnin_s,
        "train_s": train_s,
        "steady_ms_per_step": float(np.median([r["ms_step"] for r in traj_rows[1:]])) if len(traj_rows) > 1 else traj_rows[0]["ms_step"],
        "peak_vram_MB": peak_mb,
        "final_train_energy_per_e_Ha": traj_rows[-1]["energy_per_e_Ha"],
        "final_train_variance_per_e_Ha2": traj_rows[-1]["variance_per_e_Ha2"],
        "clip_fraction": float(np.mean([r["was_clipped"] for r in traj_rows])),
        "dp_fs_median": float(np.median([r["dp_fs_norm"] for r in traj_rows])),
        "inference_reblocked": fp_stats,
    }
    return summary


def cmd_train(args):
    out_dir = ensure_out_dir(args.out_dir)
    if args.a_list and args.system.lower().startswith("lih-"):
        a_vals = [float(x) for x in args.a_list.split(",") if x.strip()]
    else:
        a_vals = [float(args.a_bohr)]

    opt_label = args.optimizer or (f"coupled_{args.coupled_regime}" if args.coupled_regime != "none" else "streaming_kfac")
    runs = []
    for a_v in a_vals:
        tag = f"{args.system}_{opt_label}_a{a_v:.3f}" if len(a_vals) > 1 else f"{args.system}_{opt_label}"
        runs.append(_run_single_train(args, a_v, tag))

    eos_fit = None
    if len(runs) >= 4 and all(r.get("vol_per_FU_bohr3") is not None for r in runs):
        vols = [r["vol_per_FU_bohr3"] for r in runs]
        enes = [
            (r["inference_reblocked"]["mean_per_FU_Ha"]
             if r.get("inference_reblocked") and "mean_per_FU_Ha" in r["inference_reblocked"]
             else r["final_train_energy_per_e_Ha"] * 4.0)
            for r in runs
        ]
        try:
            eos_fit = fit_birch_murnaghan_3rd(vols, enes)
            # For Rock-Salt B1 LiH, V_per_FU = a^3 / 4 -> a0 = (4 * V0)^(1/3)
            eos_fit["a0_bohr"] = float((4.0 * eos_fit["V0_bohr3_per_FU"]) ** (1.0 / 3.0))
            eos_fit["a0_angstrom"] = eos_fit["a0_bohr"] * 0.529177210903
        except Exception as exc:
            eos_fit = {"error": str(exc)}

    out = {"tag": "train", "runs": runs, "eos_birch_murnaghan": eos_fit}
    write_json(out_dir / "train_summary.json", out)
    print("@@RESULT@@ " + json.dumps(out))
    return out


# =============================================================================
# 7. Multi-GPU Strong Scaling & Parity (`multigpu`)
# =============================================================================

def cmd_multigpu(args):
    arch = resolve_arch(args)
    gc.set_precision(args.precision)
    n_avail = len(jax.local_devices())
    n_dev = n_avail if args.n_devices is None else min(int(args.n_devices), n_avail)
    n_w = int(args.n_walkers)
    if n_w % n_dev != 0:
        raise ValueError(f"n_walkers={n_w} must be divisible by n_devices={n_dev}")
    n_loc = n_w // n_dev
    mb = min(int(args.micro_batch), n_loc)
    if n_loc % mb != 0:
        mb = math.gcd(n_loc, mb)
    cb = _resolve_coord_arg(args.coord_block)
    bloch_strategy = args.bloch_strategy
    donate_carry = bool(args.donate_carry)

    optimizers = [x.strip() for x in args.optimizers.split(",") if x.strip()]
    rows = []
    for opt_name in optimizers:
        if opt_name not in ("minsr", "streaming_kfac", "streaming_cgsr"):
            rows.append({"optimizer": opt_name, "status": "SKIPPED_SINGLE_GPU_ONLY"})
            continue

        # 1-device reference (same global N_w)
        spec = build_system_spec(
            args.system, n_walkers=n_w, mode=args.mode, arch=arch,
            seed=args.seed, mcmc_steps=int(args.mcmc_steps), a_bohr=args.a_bohr, rs=args.rs,
        )
        _, pdt = gc._spec_dtypes(spec)
        lr_arr = jnp.asarray(args.lr, dtype=pdt)
        _, step_kw_full, _, _, init_ss, _ = _resolve_coupled_options(
            args, spec, opt_override=opt_name, n_devices=n_dev
        )
        sh_kw = _filter_sharded_kwargs(step_kw_full)

        # Single-device timing
        gc.clear_caches()
        step1 = gc.make_vmc_step(
            spec, micro_batch=mb, coord_block_size=cb,
            scan_dets=bool(args.scan_dets), optimizer=opt_name,
            bloch_strategy=bloch_strategy, donate_carry=donate_carry,
            **sh_kw,
        )
        c1 = gc.init_carry(spec, step_size=init_ss, optimizer=opt_name)
        c1, (e1_0, _) = step1(c1, lr_arr)
        jax.block_until_ready(e1_0)
        reset_peak_mem()
        t0 = time.perf_counter()
        for _ in range(int(args.n_steps)):
            c1, (e1, _) = step1(c1, lr_arr)
        jax.block_until_ready(e1)
        ms_1dev = (time.perf_counter() - t0) * 1e3 / max(int(args.n_steps), 1)
        vram_1dev = peak_vram_mb()

        # K-device pmap timing
        gc.clear_caches()
        step_k = gc.make_sharded_vmc_step(
            spec, micro_batch=mb, n_devices=n_dev,
            coord_block_size=cb, scan_dets=bool(args.scan_dets),
            optimizer=opt_name, bloch_strategy=bloch_strategy,
            donate_carry=donate_carry, **sh_kw,
        )
        ck = gc.init_sharded_carry(spec, n_devices=n_dev, step_size=init_ss, optimizer=opt_name)
        ck, (ek_0, _) = step_k(ck, lr_arr)
        jax.block_until_ready(ek_0)
        reset_peak_mem()
        t0 = time.perf_counter()
        for _ in range(int(args.n_steps)):
            ck, (ek, _) = step_k(ck, lr_arr)
        jax.block_until_ready(ek)
        ms_kdev = (time.perf_counter() - t0) * 1e3 / max(int(args.n_steps), 1)
        vram_kdev = peak_vram_mb()

        # Exact parity check (mcmc_steps=0 so RNG stream per device matches identically;
        # run 2 steps when minsr_spring_mu > 0 to verify projected-momentum parity across devices)
        spec0 = dict(spec, mcmc_steps=0)
        s1_0 = gc.make_vmc_step(spec0, micro_batch=mb, coord_block_size=cb,
                                scan_dets=bool(args.scan_dets), optimizer=opt_name,
                                bloch_strategy=bloch_strategy, donate_carry=False, **sh_kw)
        sk_0 = gc.make_sharded_vmc_step(spec0, micro_batch=mb, n_devices=n_dev,
                                        coord_block_size=cb,
                                        scan_dets=bool(args.scan_dets), optimizer=opt_name,
                                        bloch_strategy=bloch_strategy, donate_carry=False, **sh_kw)
        n_par = 2 if (opt_name == "minsr" and float(sh_kw.get("minsr_spring_mu", 0.0)) > 0.0) else 1
        c1_p = gc.init_carry(spec0, step_size=init_ss, optimizer=opt_name)
        ck_p = gc.init_sharded_carry(spec0, n_devices=n_dev, step_size=init_ss, optimizer=opt_name)
        for _ in range(n_par):
            c1_p, (e1_p, _) = s1_0(c1_p, lr_arr)
            ck_p, (ek_p, _) = sk_0(ck_p, lr_arr)
        pk0 = jax.tree_util.tree_map(lambda x: x[0], ck_p[0])
        parity_dE = float(abs(e1_p - ek_p[0]))
        parity_dP = max(float(jnp.max(jnp.abs(a - b)))
                        for a, b in zip(jax.tree_util.tree_leaves(c1_p[0]), jax.tree_util.tree_leaves(pk0)))
        tol_dP = 1e-5 if (opt_name == "minsr" and str(sh_kw.get("minsr_jac_dtype")).lower() in ("float32", "fp32", "f32")) else 1e-10

        speedup = float(ms_1dev / ms_kdev)
        rows.append({
            "system": args.system, "arch": args.arch, "mode": args.mode,
            "optimizer": opt_name, "coupled_regime": getattr(args, "coupled_regime", "none"),
            "minsr_spring_mu": float(sh_kw.get("minsr_spring_mu", 0.0)),
            "minsr_jac_dtype": sh_kw.get("minsr_jac_dtype") if opt_name == "minsr" else None,
            "minsr_gram_precision": sh_kw.get("minsr_gram_precision") if opt_name == "minsr" else None,
            "clip_mode": sh_kw.get("clip_mode", "l2"),
            "n_devices": n_dev, "n_walkers": n_w, "micro_batch": mb,
            "bloch_strategy": bloch_strategy, "donate_carry": donate_carry,
            "ms_1dev": ms_1dev, "ms_kdev": ms_kdev,
            "strong_speedup": speedup,
            "parallel_efficiency": speedup / n_dev,
            "vram_1dev_MB": vram_1dev, "vram_kdev_per_dev_MB": vram_kdev,
            "parity_steps": n_par,
            "parity_dE": parity_dE, "parity_dParams": parity_dP,
            "parity_pass": bool(parity_dE < 1e-11 and parity_dP < tol_dP),
        })

    out = {"tag": "multigpu", "n_devices": n_dev, "rows": rows}
    out_dir = ensure_out_dir(args.out_dir)
    write_json(out_dir / "multigpu.json", out)
    write_csv(out_dir / "multigpu.csv", rows)
    print("@@RESULT@@ " + json.dumps(out))
    return out


# =============================================================================
# 8. Full Orchestrated Suite (`all`)
# =============================================================================

def cmd_all(args):
    out_dir = ensure_out_dir(args.out_dir)
    results = {}
    results["env"] = cmd_env(args)
    results["verify"] = cmd_verify(args)
    results["precision"] = cmd_precision(args)
    results["vram_scaling"] = cmd_vram_scaling(args)
    results["kernel_ablation"] = cmd_kernel_ablation(args)
    results["folx_compare"] = cmd_folx_compare(args)
    if len(jax.local_devices()) >= 1:
        results["multigpu"] = cmd_multigpu(args)

    # Render concise Markdown report
    lines = [
        "# Production GPU Benchmark Report — Periodic NN-VMC (v0.2.0)",
        "",
        f"- **Backend**: `{results['env']['default_backend']}` ({results['env']['n_devices']} device(s): `{results['env']['device_kinds']}`)",
        f"- **JAX**: `{results['env']['jax_version']}` | **folx**: `{results['env']['folx_version'] or 'not installed'}`",
        f"- **System**: `{args.system}` | **Arch**: `{args.arch}` | **Mode**: `{args.mode}` (`{args.precision}`) | **Bloch**: `{args.bloch_strategy}` | **donate_carry**: `{args.donate_carry}` | **coupled_regime**: `{getattr(args, 'coupled_regime', 'none')}`",
        "",
        "## 1. Physics & Algorithm Verification Gate",
        f"- Overall pass: **{results['verify']['pass']}**",
        "",
        "## 2. Precision Gate (Single-Step + Multi-Step Drift)",
        "| Mode | max |dE|/e (mHa) | rel grad L2 (Re) | Final Drift (mHa/e) | ms/step | Pass |",
        "|------|------------------|------------------|---------------------|---------|------|",
    ]
    def _fmt(v, spec_str, suffix=""):
        if v is None:
            return "N/A"
        return format(v, spec_str) + suffix

    for r in results["precision"]["rows"]:
        lines.append(
            f"| `{r['mode']}` | {r['max_dE_per_e_mHa']:.3e} | {r['rel_grad_re_l2']:.3e} | "
            f"{_fmt(r.get('final_drift_mHa_per_e'), '.3e')} | "
            f"{_fmt(r.get('ms_per_step'), '.2f')} | {r['gate_pass']} |"
        )
    lines += [
        "",
        "## 3. Optimizer VRAM & Throughput Scaling",
        "| N_w | Optimizer | Status | XLA Temp (MB) | Peak VRAM (MB) | ms/step | walkers/s |",
        "|-----|-----------|--------|---------------|----------------|---------|-----------|",
    ]
    for r in results["vram_scaling"]["rows"]:
        lines.append(
            f"| {r['n_walkers']} | `{r['optimizer']}` | {r['status']} | "
            f"{_fmt(r.get('xla_temp_MB'), '.1f')} | "
            f"{_fmt(r.get('peak_vram_MB'), '.1f')} | "
            f"{_fmt(r.get('ms_per_step'), '.2f')} | "
            f"{_fmt(r.get('walkers_per_sec'), '.1f')} |"
        )
    lines += [
        "",
        "## 4. Kernel Ablation (Left-Tiled + scan_dets vs Unblocked vs Paper Ref)",
        "| Variant | Status | C_b | XLA Temp (MB) | Peak VRAM (MB) | ms/eval | Speedup vs Ref | max rel err |",
        "|---------|--------|-----|---------------|----------------|---------|----------------|-------------|",
    ]
    for r in results["kernel_ablation"]["rows"]:
        lines.append(
            f"| `{r['variant']}` | {r['status']} | {r.get('coord_block', 'N/A')} | "
            f"{_fmt(r.get('xla_temp_MB'), '.1f')} | "
            f"{_fmt(r.get('peak_vram_MB'), '.1f')} | "
            f"{_fmt(r.get('ms_per_eval'), '.2f')} | "
            f"{_fmt(r.get('speedup_vs_ref'), '.2f', 'x')} | "
            f"{_fmt(r.get('max_rel_err_vs_ref'), '.2e')} |"
        )
    lines += [
        "",
        "## 5. Official `folx` & JAX Nested Autodiff Comparison",
        "| Method | Status | XLA Temp (MB) | Peak VRAM (MB) | ms/eval | Ours Speedup | max |dE| (Ha) |",
        "|--------|--------|---------------|----------------|---------|--------------|---------------|",
    ]
    for r in results["folx_compare"]["rows"]:
        lines.append(
            f"| `{r['method']}` | {r['status']} | "
            f"{_fmt(r.get('xla_temp_MB'), '.1f')} | "
            f"{_fmt(r.get('peak_vram_MB'), '.1f')} | "
            f"{_fmt(r.get('ms_per_eval'), '.2f')} | "
            f"{_fmt(r.get('ours_speedup_over_method'), '.2f', 'x')} | "
            f"{_fmt(r.get('max_abs_dE_vs_ours_Ha'), '.2e')} |"
        )
    report_path = out_dir / "PRODUCTION_GPU_BENCHMARK_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved report to {report_path}")
    return results


# =============================================================================
# CLI Parser
# =============================================================================

def add_common_args(p):
    p.add_argument("--out-dir", default=str(SCRIPT_DIR / "production_results"),
                   help="Output directory for JSON/CSV/checkpoints/reports.")
    p.add_argument("--xla-cache", default=os.environ.get("JAX_COMPILATION_CACHE_DIR", ""),
                   help="Persistent XLA compilation cache directory.")
    p.add_argument("--system", default="lih-32e",
                   help="System preset: lih-{4e,8e,16e,32e,64e,108e,128e}, heg-<N>e, hchain-<N>e.")
    p.add_argument("--arch", default="medium", choices=list(ARCH_PRESETS.keys()),
                   help="Architecture preset (tiny/toy/medium/prod).")
    p.add_argument("--d1", type=int, default=None, help="Override 1-electron width d1.")
    p.add_argument("--d2", type=int, default=None, help="Override 2-electron width d2.")
    p.add_argument("--n-det", type=int, default=None, help="Override determinant count.")
    p.add_argument("--n-layers", type=int, default=None, help="Override trunk depth L.")
    p.add_argument("--no-spin-split", action="store_true", help="Disable FermiNet spin-split pooling.")
    p.add_argument("--mode", default="mixed_fp32", choices=list(gc.DTYPE_MODES))
    p.add_argument("--precision", default="highest", choices=list(gc.PRECISIONS))
    p.add_argument("--coord-block", type=int, default=0,
                   help="Coordinate tile size C_b (<=0: backend-aware auto: 32 on GPU, 16 on CPU).")
    p.add_argument("--bloch-strategy", default="auto", choices=list(gc.BLOCH_STRATEGIES),
                   help="Bloch contraction strategy (auto/left_tiled/unblocked).")
    p.add_argument("--scan-dets", action="store_true", default=False,
                   help="Scan over determinants (default False: Pareto-optimal on GPU, 1.7x faster).")
    p.add_argument("--no-scan-dets", dest="scan_dets", action="store_false")
    p.add_argument("--donate-carry", action="store_true", default=False,
                   help="Enable XLA in-place carry buffer donation (donate_argnums=(0,)) in VMC steps.")
    p.add_argument("--a-bohr", type=float, default=7.674, help="LiH conventional cubic a in Bohr.")
    p.add_argument("--rs", type=float, default=1.5, help="HEG Wigner-Seitz radius r_s.")
    p.add_argument("--seed", type=int, default=301)


def add_coupled_args(p):
    p.add_argument("--coupled-regime", default="none", choices=["none", "production", "cold_start"],
                   help="v0.2.0 coupled sampler-optimizer preset (none/production/cold_start).")
    p.add_argument("--memory-budget-gb", type=float, default=None,
                   help="Per-device HBM/RAM budget (GiB) for coupled optimizer tier selection.")
    p.add_argument("--mcmc-proposal", default=None, choices=list(gc.MCMC_PROPOSALS),
                   help="MCMC proposal override (isotropic/core_valence_aniso/auto).")
    p.add_argument("--mcmc-aniso-ratio", type=float, default=None,
                   help="Valence/core step-size ratio gamma for core_valence_aniso (default 3.2).")
    p.add_argument("--mcmc-aniso-rc", type=float, default=None,
                   help="Core cutoff radius r_c in Bohr (default charge-adaptive 2.25/Z_heavy).")
    p.add_argument("--clip-mode", default=None, choices=list(gc.CLIP_MODES),
                   help="Trust-region clipping mode (l2/fubini_study).")
    p.add_argument("--fs-norm-constraint", type=float, default=None,
                   help="Fubini-Study step norm cap delta_FS (production=0.08, cold_start=0.15*sqrt(N_e)).")
    p.add_argument("--minsr-spring-mu", type=float, default=None,
                   help="Exact Full-Batch SPRING projected momentum mu in [0, 1) for minsr.")
    p.add_argument("--minsr-jac-dtype", default=None, choices=["auto", "none", "float64", "float32"],
                   help="Override MinSR Jacobian storage dtype (float64/float32).")
    p.add_argument("--minsr-gram-precision", default=None, choices=["auto", "none", "highest", "high", "default", "tf32"],
                   help="Override matmul precision strictly on MinSR Gram O@O^T (e.g., tf32 under global highest).")
    p.add_argument("--momentum-beta", type=float, default=None,
                   help="Heavy-ball momentum beta override (use 0.0 with projected momentum).")
    p.add_argument("--spring-epochs", type=int, default=None,
                   help="Number of randomized Block-Kaczmarz sweeps per step for streaming_spring.")
    p.add_argument("--no-coupling-guard", action="store_true", default=False,
                   help="Disable heavy-atom sampler-optimizer mismatch RuntimeWarning.")


def build_parser():
    ap = argparse.ArgumentParser(description="Production GPU Benchmark Suite for Periodic NN-VMC (v0.2.0).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_env = sub.add_parser("env", help="Report hardware, JAX, and folx environment.")
    add_common_args(p_env)

    p_ver = sub.add_parser("verify", help="Run machine-precision physics, optimizer & v0.2.0 coupled gate.")
    add_common_args(p_ver)

    p_pre = sub.add_parser("precision", help="Single-step + multi-step precision gate.")
    add_common_args(p_pre)
    add_coupled_args(p_pre)
    p_pre.add_argument("--n-walkers", type=int, default=64)
    p_pre.add_argument("--micro-batch", type=int, default=16)
    p_pre.add_argument("--drift-steps", type=int, default=10)
    p_pre.add_argument("--mcmc-steps", type=int, default=4)
    p_pre.add_argument("--optimizer", default="streaming_kfac", choices=list(gc.OPTIMIZERS))
    p_pre.add_argument("--lr", type=float, default=None,
                       help="Learning rate override (defaults to coupled recommended LR when set, else 1e-2).")
    p_pre.add_argument("--max-drift-mha", type=float, default=1.0,
                       help="Maximum allowed multi-step trajectory drift (mHa/e) for precision gate_pass.")
    p_pre.add_argument("--include-gram-tf32", action="store_true", default=False,
                       help="When optimizer=minsr, also evaluate mixed_fp32_highest_gram_tf32 mode.")

    p_vram = sub.add_parser("vram_scaling", help="VRAM & throughput scaling across optimizers and N_w.")
    add_common_args(p_vram)
    add_coupled_args(p_vram)
    p_vram.add_argument("--walkers-list", default="64,256,512,1024,2048")
    p_vram.add_argument("--optimizers", default="minsr,streaming_kfac,streaming_spring")
    p_vram.add_argument("--micro-batch", type=int, default=16)
    p_vram.add_argument("--mcmc-steps", type=int, default=4)
    p_vram.add_argument("--n-steps", type=int, default=3)
    p_vram.add_argument("--lr", type=float, default=1e-2)
    p_vram.add_argument("--compile-only", action="store_true")
    p_vram.add_argument("--isolate-subprocesses", action="store_true", default=False,
                        help="Run each (N_w, optimizer) cell in a fresh child process to prevent BFC VRAM contamination.")
    p_vram.add_argument("--_vram-single-cell", action="store_true", default=False, help=argparse.SUPPRESS)

    p_folx = sub.add_parser("folx_compare", help="Direct official folx vs Ours vs JAX autodiff benchmark.")
    add_common_args(p_folx)
    p_folx.add_argument("--n-walkers", type=int, default=256)
    p_folx.add_argument("--micro-batch", type=int, default=16)
    p_folx.add_argument("--n-reps", type=int, default=3)
    p_folx.add_argument("--folx-sparsity", type=int, default=6)
    p_folx.add_argument("--skip-autodiff", action="store_true")
    p_folx.add_argument("--skip-folx-unbatched", action="store_true", default=False,
                        help="Skip unbatched official_folx (prevents ptxas hang at large N_w).")

    p_kab = sub.add_parser("kernel_ablation", help="Ablate left_tiled (scan_dets=True/False) vs unblocked vs paper_ref_baseline.")
    add_common_args(p_kab)
    p_kab.add_argument("--n-walkers", type=int, default=64)
    p_kab.add_argument("--micro-batch", type=int, default=16)
    p_kab.add_argument("--n-reps", type=int, default=3)
    p_kab.add_argument("--compile-only", action="store_true")
    p_kab.add_argument("--skip-aux-kernels", action="store_true")

    p_tr = sub.add_parser("train", help="Production VMC training + Flyvbjerg-Petersen inference + LiH EOS.")
    add_common_args(p_tr)
    add_coupled_args(p_tr)
    p_tr.add_argument("--n-walkers", type=int, default=1024)
    p_tr.add_argument("--n-twists", type=int, default=1)
    p_tr.add_argument("--micro-batch", type=int, default=32)
    p_tr.add_argument("--optimizer", default=None, choices=list(gc.OPTIMIZERS),
                      help="Optimizer override (defaults to coupled recommendation when --coupled-regime is set, else streaming_kfac).")
    p_tr.add_argument("--steps", type=int, default=5000)
    p_tr.add_argument("--burnin-steps", type=int, default=None,
                      help="Burn-in steps override (auto-sized >=250 for heavy atoms in coupled mode, else 50).")
    p_tr.add_argument("--mcmc-steps", type=int, default=10)
    p_tr.add_argument("--infer-steps", type=int, default=200)
    p_tr.add_argument("--lr", type=float, default=None,
                      help="Initial learning rate override (defaults to coupled fidelity law, else 2e-2).")
    p_tr.add_argument("--lr-decay-steps", type=float, default=2000.0)
    p_tr.add_argument("--damping", type=float, default=1e-3)
    p_tr.add_argument("--log-every", type=int, default=50)
    p_tr.add_argument("--save-every", type=int, default=500)
    p_tr.add_argument("--a-list", default="", help="Comma-separated LiH a_bohr values for EOS fit.")
    p_tr.add_argument("--n-real", type=int, default=None)
    p_tr.add_argument("--n-rec", type=int, default=None)

    p_mg = sub.add_parser("multigpu", help="Multi-GPU strong scaling & parity check via pmap.")
    add_common_args(p_mg)
    add_coupled_args(p_mg)
    p_mg.add_argument("--n-devices", type=int, default=None)
    p_mg.add_argument("--n-walkers", type=int, default=512)
    p_mg.add_argument("--micro-batch", type=int, default=16)
    p_mg.add_argument("--optimizers", default="streaming_kfac,minsr")
    p_mg.add_argument("--mcmc-steps", type=int, default=4)
    p_mg.add_argument("--n-steps", type=int, default=3)
    p_mg.add_argument("--lr", type=float, default=1e-2)

    p_all = sub.add_parser("all", help="Run full verification + benchmark suite and write Markdown report.")
    add_common_args(p_all)
    add_coupled_args(p_all)
    p_all.add_argument("--n-walkers", type=int, default=256)
    p_all.add_argument("--walkers-list", default="64,256,512")
    p_all.add_argument("--micro-batch", type=int, default=16)
    p_all.add_argument("--optimizers", default="minsr,streaming_kfac,streaming_spring")
    p_all.add_argument("--optimizer", default="streaming_kfac", choices=list(gc.OPTIMIZERS))
    p_all.add_argument("--drift-steps", type=int, default=10)
    p_all.add_argument("--mcmc-steps", type=int, default=4)
    p_all.add_argument("--n-steps", type=int, default=3)
    p_all.add_argument("--n-reps", type=int, default=3)
    p_all.add_argument("--folx-sparsity", type=int, default=6)
    p_all.add_argument("--skip-autodiff", action="store_true")
    p_all.add_argument("--skip-folx-unbatched", action="store_true", default=False)
    p_all.add_argument("--skip-aux-kernels", action="store_true")
    p_all.add_argument("--compile-only", action="store_true")
    p_all.add_argument("--isolate-subprocesses", action="store_true", default=False)
    p_all.add_argument("--include-gram-tf32", action="store_true", default=False)
    p_all.add_argument("--n-devices", type=int, default=None)
    p_all.add_argument("--lr", type=float, default=None)
    p_all.add_argument("--max-drift-mha", type=float, default=1.0)

    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    configure_xla_cache(getattr(args, "xla_cache", ""))
    dispatch = {
        "env": cmd_env,
        "verify": cmd_verify,
        "precision": cmd_precision,
        "vram_scaling": cmd_vram_scaling,
        "folx_compare": cmd_folx_compare,
        "kernel_ablation": cmd_kernel_ablation,
        "train": cmd_train,
        "multigpu": cmd_multigpu,
        "all": cmd_all,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
