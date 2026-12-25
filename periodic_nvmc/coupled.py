"""Coupled sampler-optimizer-trust-region configuration and entrypoints."""

import math
import sys

import numpy as np

from .config import _choose_exact_divisor, _detect_device_memory_limit_gb, count_params
from .mcmc import _resolve_mcmc_proposal
from .sharded import make_sharded_vmc_step
from .vmc import make_burnin_fn, make_vmc_step


def _query_device_memory_limit_gb():
    """Respect monkeypatches on ``periodic_nvmc.core._detect_device_memory_limit_gb``."""
    core_mod = sys.modules.get("periodic_nvmc.core")
    if core_mod is not None:
        fn = getattr(core_mod, "_detect_device_memory_limit_gb", None)
        if fn is not None and fn is not _detect_device_memory_limit_gb:
            return fn()
    return _detect_device_memory_limit_gb()


def recommend_coupled_config(spec, n_devices=1, memory_budget_gb=None, prefer_exact=True,
                             regime="production", fs_norm_per_electron=0.15, spring_mu=0.85,
                             clamp_to_device_limit=True):
    """Jointly recommend sampler, natural-gradient optimizer, trust region, and burn-in parameters."""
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
    device_limit_gb = _query_device_memory_limit_gb()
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
    """Zero-footgun VMC step constructor pairing sampler, exact SR optimizer, and FS trust region."""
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
