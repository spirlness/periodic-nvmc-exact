#!/usr/bin/env python3
"""Turnkey A100-80GB P0 + P1 Closure Benchmark Suite for Periodic NN-VMC (v0.2.0).

Executes all GPU-only measurements needed to close the P0 benchmark hygiene items
and validate the P1 algorithmic optimizations on an NVIDIA A100-SXM4-80GB node:

  Stage 1 (P0 + P1.1): Subprocess-isolated IEEE-highest VRAM & throughput scaling on
      LiH-64e (N_w in {512, 1024, 2048}, no-scan-dets, donate-carry) for:
        - minsr (single-buffer 1x-O, fp32 Jacobian, IEEE highest Gram)
        - minsr (single-buffer 1x-O, fp32 Jacobian, TF32-only Gram under global highest)
        - streaming_cgsr (O(P) exact CG-SR)
        - streaming_kfac / streaming_spring
  Stage 2 (P0 + P1.2): 20-step A100 precision gates on LiH-64e (N_w=256, m=32) for:
        - minsr (fp32 Jac, IEEE highest vs Gram-only TF32 vs full TF32 vs exact FP64)
        - streaming_cgsr (IEEE highest vs full TF32 vs exact FP64)
  Stage 3 (P0): Large-cell HBM closure on LiH-108e & LiH-128e (N_w in {512, 1024}, m=16)
      for single-buffer minsr (fp32 Jac) vs O(P) streaming_cgsr.
  Stage 4 (P0): Backport regression checks on GPU:
        - kernel_ablation on HEG-14e (r_s=rs + paper_ref fallback)
        - folx_compare on LiH-64e at N_w=1024 with --skip-folx-unbatched

Usage (on A100 GPU node / Colab):
  python3 run_a100_p0_p1_suite.py --out-dir ./a100_p0_p1_results
  python3 run_a100_p0_p1_suite.py --stages 1,2 --out-dir ./a100_p0_p1_results
  python3 run_a100_p0_p1_suite.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE / "run_production_gpu_benchmark.py"


def build_jobs(out_dir: Path, xla_cache: str, arch: str, micro_batch_64e: int, micro_batch_large: int,
               precision_steps: int, precision_walkers: int) -> list[dict]:
    py = sys.executable
    common_xla = ["--xla-cache", xla_cache] if xla_cache else []
    env_ieee = {"JAX_DEFAULT_MATMUL_PRECISION": "highest", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}

    jobs = [
        # --- Stage 1: Clean subprocess-isolated LiH-64e VRAM + throughput under IEEE highest ---
        {
            "stage": 1,
            "name": "stage1a_lih64e_vram_ieee_minsr_and_streaming",
            "desc": "LiH-64e isolated IEEE-highest VRAM & throughput (single-buffer MinSR fp32-jac, CG-SR, K-FAC, SPRING)",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "vram_scaling",
                "--system", "lih-64e",
                "--arch", arch,
                "--mode", "mixed_fp32",
                "--precision", "highest",
                "--walkers-list", "512,1024,2048",
                "--optimizers", "minsr,streaming_cgsr,streaming_kfac,streaming_spring",
                "--micro-batch", str(micro_batch_64e),
                "--mcmc-steps", "4",
                "--n-steps", "3",
                "--no-scan-dets",
                "--donate-carry",
                "--coupled-regime", "production",
                "--minsr-jac-dtype", "float32",
                "--minsr-gram-precision", "highest",
                "--isolate-subprocesses",
                "--out-dir", str(out_dir / "stage1a_lih64e_vram_ieee"),
                *common_xla,
            ],
        },
        {
            "stage": 1,
            "name": "stage1b_lih64e_vram_gram_tf32_minsr",
            "desc": "LiH-64e isolated MinSR (single-buffer fp32-jac) with Gram-only TF32 under global IEEE highest",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "vram_scaling",
                "--system", "lih-64e",
                "--arch", arch,
                "--mode", "mixed_fp32",
                "--precision", "highest",
                "--walkers-list", "512,1024,2048",
                "--optimizers", "minsr",
                "--micro-batch", str(micro_batch_64e),
                "--mcmc-steps", "4",
                "--n-steps", "3",
                "--no-scan-dets",
                "--donate-carry",
                "--coupled-regime", "production",
                "--minsr-jac-dtype", "float32",
                "--minsr-gram-precision", "tf32",
                "--isolate-subprocesses",
                "--out-dir", str(out_dir / "stage1b_lih64e_vram_gram_tf32"),
                *common_xla,
            ],
        },
        # --- Stage 2: 20-step precision gates for MinSR (IEEE vs Gram-TF32 vs full TF32) & CG-SR ---
        {
            "stage": 2,
            "name": "stage2a_lih64e_precision_minsr_20step",
            "desc": f"LiH-64e {precision_steps}-step precision gate for coupled MinSR (fp32-jac, incl. Gram-only TF32)",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "precision",
                "--system", "lih-64e",
                "--arch", arch,
                "--n-walkers", str(precision_walkers),
                "--micro-batch", str(micro_batch_64e),
                "--drift-steps", str(precision_steps),
                "--mcmc-steps", "4",
                "--optimizer", "minsr",
                "--no-scan-dets",
                "--donate-carry",
                "--coupled-regime", "production",
                "--minsr-jac-dtype", "float32",
                "--include-gram-tf32",
                "--out-dir", str(out_dir / "stage2a_precision_minsr"),
                *common_xla,
            ],
        },
        {
            "stage": 2,
            "name": "stage2b_lih64e_precision_cgsr_20step",
            "desc": f"LiH-64e {precision_steps}-step precision gate for coupled streaming_cgsr",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "precision",
                "--system", "lih-64e",
                "--arch", arch,
                "--n-walkers", str(precision_walkers),
                "--micro-batch", str(micro_batch_64e),
                "--drift-steps", str(precision_steps),
                "--mcmc-steps", "4",
                "--optimizer", "streaming_cgsr",
                "--no-scan-dets",
                "--donate-carry",
                "--coupled-regime", "production",
                "--out-dir", str(out_dir / "stage2b_precision_cgsr"),
                *common_xla,
            ],
        },
        # --- Stage 3: LiH-108e and LiH-128e HBM closure ---
        {
            "stage": 3,
            "name": "stage3a_lih108e_hbm_closure",
            "desc": "LiH-108e isolated IEEE-highest HBM closure (single-buffer MinSR fp32-jac vs streaming_cgsr)",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "vram_scaling",
                "--system", "lih-108e",
                "--arch", arch,
                "--mode", "mixed_fp32",
                "--precision", "highest",
                "--walkers-list", "512,1024",
                "--optimizers", "minsr,streaming_cgsr",
                "--micro-batch", str(micro_batch_large),
                "--mcmc-steps", "4",
                "--n-steps", "2",
                "--no-scan-dets",
                "--donate-carry",
                "--coupled-regime", "production",
                "--minsr-jac-dtype", "float32",
                "--minsr-gram-precision", "tf32",
                "--isolate-subprocesses",
                "--out-dir", str(out_dir / "stage3a_lih108e_hbm"),
                *common_xla,
            ],
        },
        {
            "stage": 3,
            "name": "stage3b_lih128e_hbm_closure",
            "desc": "LiH-128e isolated IEEE-highest HBM closure (single-buffer MinSR fp32-jac vs streaming_cgsr)",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "vram_scaling",
                "--system", "lih-128e",
                "--arch", arch,
                "--mode", "mixed_fp32",
                "--precision", "highest",
                "--walkers-list", "512,1024",
                "--optimizers", "minsr,streaming_cgsr",
                "--micro-batch", str(micro_batch_large),
                "--mcmc-steps", "4",
                "--n-steps", "2",
                "--no-scan-dets",
                "--donate-carry",
                "--coupled-regime", "production",
                "--minsr-jac-dtype", "float32",
                "--minsr-gram-precision", "tf32",
                "--isolate-subprocesses",
                "--out-dir", str(out_dir / "stage3b_lih128e_hbm"),
                *common_xla,
            ],
        },
        # --- Stage 4: Backport regression checks (HEG-14e kernel ablation + LiH-64e folx safe compare) ---
        {
            "stage": 4,
            "name": "stage4a_heg14e_kernel_ablation",
            "desc": "HEG-14e kernel_ablation verifying r_s=rs fix and paper_ref compat fallback",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "kernel_ablation",
                "--system", "heg-14e",
                "--arch", arch,
                "--mode", "mixed_fp32",
                "--precision", "highest",
                "--n-walkers", "256",
                "--micro-batch", "32",
                "--n-reps", "3",
                "--out-dir", str(out_dir / "stage4a_heg14e_kernel_ablation"),
                *common_xla,
            ],
        },
        {
            "stage": 4,
            "name": "stage4b_lih64e_folx_1024w_safe",
            "desc": "LiH-64e N_w=1024 folx_compare with --skip-folx-unbatched (prevents ptxas hang)",
            "env": env_ieee,
            "cmd": [
                py, "-u", str(BENCH), "folx_compare",
                "--system", "lih-64e",
                "--arch", arch,
                "--mode", "mixed_fp32",
                "--precision", "highest",
                "--n-walkers", "1024",
                "--micro-batch", str(micro_batch_64e),
                "--n-reps", "3",
                "--no-scan-dets",
                "--skip-autodiff",
                "--skip-folx-unbatched",
                "--out-dir", str(out_dir / "stage4b_lih64e_folx_1024w"),
                *common_xla,
            ],
        },
    ]
    return jobs


def main():
    ap = argparse.ArgumentParser(description="Turnkey A100 P0+P1 Benchmark Runner for Periodic NN-VMC.")
    ap.add_argument("--out-dir", default="./a100_p0_p1_results", help="Root output directory.")
    ap.add_argument("--xla-cache", default="", help="Optional XLA persistent compilation cache directory.")
    ap.add_argument("--arch", default="prod", choices=["tiny", "toy", "medium", "prod"],
                    help="Architecture preset (default: prod, matching A100 P=1.41M benchmark).")
    ap.add_argument("--stages", default="1,2,3,4", help="Comma-separated stages to execute (1,2,3,4).")
    ap.add_argument("--micro-batch-64e", type=int, default=32, help="Micro-batch size for LiH-64e stages.")
    ap.add_argument("--micro-batch-large", type=int, default=16, help="Micro-batch size for LiH-108e/128e stages.")
    ap.add_argument("--precision-steps", type=int, default=20, help="Trajectory length for Stage-2 precision gates.")
    ap.add_argument("--precision-walkers", type=int, default=256, help="Walker count for Stage-2 precision gates.")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    ap.add_argument("--stop-on-error", action="store_true", help="Abort immediately if any job returns non-zero.")
    args = ap.parse_args()

    selected = {int(s.strip()) for s in args.stages.split(",") if s.strip()}
    out_dir = Path(args.out_dir).resolve()
    jobs = [
        j for j in build_jobs(
            out_dir=out_dir,
            xla_cache=args.xla_cache,
            arch=args.arch,
            micro_batch_64e=args.micro_batch_64e,
            micro_batch_large=args.micro_batch_large,
            precision_steps=args.precision_steps,
            precision_walkers=args.precision_walkers,
        )
        if j["stage"] in selected
    ]

    if args.dry_run:
        print(f"DRY RUN: {len(jobs)} jobs selected for stages {sorted(selected)} (out_dir={out_dir})")
        for idx, j in enumerate(jobs, 1):
            env_str = " ".join(f"{k}={v}" for k, v in j["env"].items())
            print(f"\n[{idx}/{len(jobs)}] Stage {j['stage']} — {j['name']}")
            print(f"  Desc: {j['desc']}")
            print(f"  Cmd : {env_str} {' '.join(j['cmd'])}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for idx, j in enumerate(jobs, 1):
        print(f"\n{'='*78}\n[{idx}/{len(jobs)}] Stage {j['stage']} — {j['name']}\n  {j['desc']}\n{'='*78}", flush=True)
        env = dict(os.environ)
        env.update(j["env"])
        t0 = time.perf_counter()
        proc = subprocess.run(j["cmd"], env=env, cwd=str(HERE))
        dt = time.perf_counter() - t0
        rec = {
            "stage": j["stage"],
            "name": j["name"],
            "returncode": int(proc.returncode),
            "elapsed_s": round(dt, 2),
            "status": "OK" if proc.returncode == 0 else "FAILED",
        }
        summary.append(rec)
        print(f"--> {j['name']}: {rec['status']} (rc={proc.returncode}, {dt:.1f}s)", flush=True)
        if proc.returncode != 0 and args.stop_on_error:
            break

    manifest = out_dir / "a100_p0_p1_run_summary.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCompleted {len(summary)} jobs. Summary saved to {manifest}")
    for r in summary:
        print(f"  Stage {r['stage']} | {r['name']:44s} | {r['status']:6s} | {r['elapsed_s']:7.1f}s")


if __name__ == "__main__":
    main()
