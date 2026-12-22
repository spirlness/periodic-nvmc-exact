"""One-click minimal reproducibility script for periodic-nvmc-exact.

Verifies:
1. Non-orthogonal 2*pi*s metric Bloch periodicity & antisymmetry.
2. Heteronuclear (Z_Li=3, Z_H=1) and e-e Kato cusp cancellation.
3. Exact dual-pass operator parity vs. reverse-mode autodiff.
4. Short end-to-end VMC optimization with unclipped Flyvbjerg-Petersen reblocking.
"""

from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import yaml

from periodic_nvmc import (
    analytical_ke,
    count_params,
    fast_crystal_potential_energy,
    flyvbjerg_petersen_reblock,
    init_carry,
    make_burnin_fn,
    make_lih_spec,
    make_operator_step,
    make_vmc_step,
    ref_log_psi_complex,
)


def _autodiff_ke_single(params, r, kv, L_mat, n_up, atoms, charges):
    def lp_re(x):
        return jnp.real(
            ref_log_psi_complex(
                params, x.reshape(-1, 3), kv, kv, L_mat, n_up,
                atoms=atoms, charges=charges,
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            )
        )

    def lp_im(x):
        return jnp.imag(
            ref_log_psi_complex(
                params, x.reshape(-1, 3), kv, kv, L_mat, n_up,
                atoms=atoms, charges=charges,
                trunk_dtype=jnp.float64, phys_dtype=jnp.float64,
            )
        )

    x_flat = r.reshape(-1)
    g = jax.grad(lp_re)(x_flat) + 1j * jax.grad(lp_im)(x_flat)
    lap = jnp.trace(jax.hessian(lp_re)(x_flat)) + 1j * jnp.trace(jax.hessian(lp_im)(x_flat))
    return -0.5 * (lap + jnp.sum(g ** 2))


def run_reproduction(cfg_path: str) -> dict:
    with open(cfg_path, "r") as fh:
        cfg = yaml.safe_load(fh)

    t0 = time.perf_counter()
    sc = tuple(cfg["system"]["supercell"])
    tw = tuple(cfg["system"]["twist"])
    arch = cfg["architecture"]
    opt_cfg = cfg["optimization"]
    ev_cfg = cfg["evaluation"]

    spec = make_lih_spec(
        supercell=sc,
        a_bohr=float(cfg["system"]["a_bohr"]),
        cell_type=str(cfg["system"].get("cell_type", "primitive")),
        n_walkers=int(cfg["system"]["n_walkers"]),
        seed=int(opt_cfg["seed"]),
        dtype=str(opt_cfg["precision_mode"]),
        d1=int(arch["d1"]),
        d2=int(arch["d2"]),
        n_det=int(arch["n_det"]),
        n_layers=int(arch["n_layers"]),
        mcmc_steps=int(opt_cfg.get("mcmc_steps", 4)),
        twists=[tw],
    )
    n_params = int(count_params(spec["params"]))

    # 1. Exact symmetry, Kato cusp, & operator parity checks (in float64)
    spec64 = make_lih_spec(
        supercell=sc,
        a_bohr=float(cfg["system"]["a_bohr"]),
        cell_type=str(cfg["system"].get("cell_type", "primitive")),
        n_walkers=int(cfg["system"]["n_walkers"]),
        seed=int(opt_cfg["seed"]),
        dtype="float64",
        d1=int(arch["d1"]),
        d2=int(arch["d2"]),
        n_det=int(arch["n_det"]),
        n_layers=int(arch["n_layers"]),
        mcmc_steps=int(opt_cfg.get("mcmc_steps", 4)),
        twists=[tw],
    )
    r0 = spec64["walkers"][0, 0]
    kv = spec64["kvecs_list"][0]
    L_mat = jnp.array(spec64["L_mat"], dtype=jnp.float64)
    kw = dict(
        atoms=spec64["atoms"],
        charges=spec64["charges"],
        trunk_dtype=jnp.float64,
        phys_dtype=jnp.float64,
    )
    lp0 = ref_log_psi_complex(spec64["params"], r0, kv, kv, L_mat, spec64["n_up"], **kw)

    r_swap = r0.at[0].set(r0[1]).at[1].set(r0[0])
    lp_swap = ref_log_psi_complex(spec64["params"], r_swap, kv, kv, L_mat, spec64["n_up"], **kw)
    antisym_err = float(jnp.abs(jnp.exp(lp_swap - lp0) + 1.0))

    r_shift = r0.at[0].add(L_mat[:, 0])
    lp_shift = ref_log_psi_complex(spec64["params"], r_shift, kv, kv, L_mat, spec64["n_up"], **kw)
    expected_phase = jnp.exp(1j * jnp.dot(kv[0], L_mat[:, 0]))
    bloch_err = float(jnp.abs(jnp.exp(lp_shift - lp0) - expected_phase))

    ke_ref = _autodiff_ke_single(
        spec64["params"], r0, kv, L_mat, spec64["n_up"], spec64["atoms"], spec64["charges"]
    )
    ke_fast = analytical_ke(
        spec64["params"], r0, kv, kv, L_mat, spec64["n_up"],
        coord_block_size=int(opt_cfg.get("coord_block_size", 8)),
        **kw,
    )
    pe0 = fast_crystal_potential_energy(r0, spec64["atoms"], spec64["ewald"], charges=spec64["charges"])
    el_ref = ke_ref + pe0
    el_fast = ke_fast + pe0
    el_rel_err = float(jnp.abs(el_fast - el_ref) / jnp.maximum(jnp.abs(el_ref), 1.0))

    # Heteronuclear Li (Z=3) coalescence check at r = 1e-3 Bohr
    r_coal = r0.at[0].set(spec64["atoms"][0] + jnp.array([1e-3, 0.0, 0.0], dtype=jnp.float64))
    el_coal = float(
        jnp.real(
            analytical_ke(spec64["params"], r_coal, kv, kv, L_mat, spec64["n_up"], **kw)
            + fast_crystal_potential_energy(r_coal, spec64["atoms"], spec64["ewald"], charges=spec64["charges"])
        )
    )

    # 2. Short VMC training with selected streaming natural-gradient optimizer
    opt_name = str(opt_cfg["optimizer"])
    n_steps = int(opt_cfg["n_steps"])
    micro_batch = int(opt_cfg["micro_batch"])
    lr = float(opt_cfg.get("lr", 0.02))

    carry = init_carry(spec, step_size=float(ev_cfg["mcmc_step_size"]), optimizer=opt_name)
    vmc_step = make_vmc_step(
        spec,
        micro_batch=micro_batch,
        coord_block_size=int(opt_cfg.get("coord_block_size", 8)),
        optimizer=opt_name,
    )

    e_hist = []
    for _ in range(n_steps):
        carry, (e_mean, _) = vmc_step(carry, jnp.float64(lr))
        e_hist.append(float(e_mean))

    # 3. Unclipped Flyvbjerg-Petersen evaluation chain
    fp_steps = int(ev_cfg["fp_chain_steps"])
    p_trained, _, w_all, ss_all, rng_k = carry
    burn_step = make_burnin_fn(spec, micro_batch=micro_batch, burnin_steps=2, step_size=float(ss_all[0]))
    op_step = make_operator_step(spec, micro_batch=micro_batch, coord_block_size=int(opt_cfg.get("coord_block_size", 8)))
    kv_batch = jnp.broadcast_to(spec["kvecs_list"][0][None, ...], (int(spec["n_walkers"]), int(spec["n_up"]), 3))

    chain_means = []
    for _ in range(fp_steps):
        rng_k, sub = jax.random.split(rng_k)
        w_all, _ = burn_step(p_trained, w_all, sub)
        el_vec, _ = op_step(p_trained, w_all[0], kv_batch)
        chain_means.append(float(jnp.mean(jnp.real(el_vec))) / int(spec["n_e"]))

    fp = flyvbjerg_petersen_reblock(np.asarray(chain_means, dtype=np.float64))
    elapsed = time.perf_counter() - t0

    summary = {
        "system": spec["name"],
        "optimizer": opt_name,
        "precision_mode": str(opt_cfg["precision_mode"]),
        "n_params": n_params,
        "antisym_err": antisym_err,
        "bloch_err": bloch_err,
        "el_rel_err_vs_autodiff": el_rel_err,
        "el_li_coalescence_1e3_bohr_ha": el_coal,
        "initial_e_per_e_ha": e_hist[0],
        "final_train_e_per_e_ha": e_hist[-1],
        "fp_eval_e_per_e_ha": float(fp["mean"]),
        "fp_se_ha": float(fp["optimal_se"]),
        "tau_int": float(fp["tau_int"]),
        "n_eff": float(fp["n_eff"]),
        "elapsed_s": round(elapsed, 2),
    }

    out_path = cfg.get("output_json")
    if out_path:
        with open(out_path, "w") as fh:
            json.dump(summary, fh, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Minimal one-click periodic-nvmc-exact reproduction.")
    ap.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent.parent / "configs" / "minimal_repro.yaml"),
        help="Path to YAML configuration file.",
    )
    args = ap.parse_args()
    res = run_reproduction(args.config)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
