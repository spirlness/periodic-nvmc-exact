# `periodic-nvmc-exact` (v0.2.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/spirlness/periodic-nvmc-exact/actions/workflows/ci.yml/badge.svg)](https://github.com/spirlness/periodic-nvmc-exact/actions/workflows/ci.yml)

Smooth, exact, and low-memory **Periodic Neural Network Variational Monte Carlo (Periodic NN-VMC)** in JAX for arbitrary non-orthogonal $3\times 3$ Bravais lattices and heteronuclear all-electron solids.

---

## Key Capabilities

- **Strictly $2\pi s$-periodic $C^\infty$ non-orthogonal metric:** Eliminates both the $-6/\pi$ boundary curvature discontinuity of piecewise $C^1$ periodic embeddings and odd-shift Bloch periodicity violations on general $3\times 3$ non-orthogonal cells (verified to `< 4.0e-15` across all 26 non-zero lattice shifts on rhombohedral Rock-Salt LiH).
- **Isolated `float64` heteronuclear Kato cusps:** Exact uncut analytical $e$–$I$ ($Z_I \ge 1$) and spin-resolved $e$–$e$ Padé–Kato cusp cancellation isolated in `float64` (`> 99.99%` cusp cancellation across $e$–Li, $e$–H, and antiparallel $e$–$e$ coalescence).
- **Dual-pass micro-batched exact Forward Laplacian (`left_tiled`):** Decouples stop-gradient local-energy evaluation (pair-sparse Forward Laplacian + zero-transpose left-tiled Bloch contraction + coordinate/determinant-blocked `complex128` LU Jacobi trace + $\mathcal{O}(N_e N_G)$ structure-factor Ewald) from first-order VMC parameter gradient accumulation via `jax.lax.scan`, achieving `~1e-15` parity with `jax.hessian`.
  - On **NVIDIA A100-SXM4-80GB** (production-width Rock-Salt LiH-64e, $P=1.385\text{M}$, IEEE FP32 `mixed_fp32`, $m=16$), `left_tiled` (`scan_dets=False`) achieves **`4.07×–4.12×` higher speed** and **`7.10×` lower measured peak VRAM** (`930.4 MB` vs `6,602.0 MB`) than matched micro-batched `folx 0.2.31`.
- **Two-tier exact SR & streaming natural gradients (v0.2.0 + P1):**
  - **Single-buffer exact `minsr`:** Pass-2A scalar-sum VJP pre-centering + Pass-2B interleaved single-buffer Jacobian construction reduces memory scaling from `2.0×–4.0× O` down to `1.00× O`, supporting `minsr_jac_dtype="float32"`, Full-Batch SPRING orthogonal projected momentum (`minsr_spring_mu`), and optional Gram-only TF32 precision (`minsr_gram_precision="tf32"`) while keeping Pass-1 $E_L$, MCMC, and Pass-2 VJP strictly in IEEE `highest`.
  - **Matrix-free `streaming_cgsr`:** $\mathcal{O}(P)$ resident memory, strictly micro-batch invariant, matching exact isotropic SR at equal steps.
  - **Streaming approximate optimizers:** Optional centered `streaming_kfac` (`kfac_centered`) and multi-epoch randomized `streaming_spring` (`spring_epochs >= 1`, `spring_shuffle`, `spring_relax`).
- **v0.2.0 Coupled Sampler–Optimizer Remediation:** Breaks heavy-atom core sampling lock-in and natural-gradient spectral distortion on multi-shell all-electron crystals via:
  1. Exact detailed-balance core–valence anisotropic Metropolis–Hastings (`mcmc_proposal="core_valence_aniso"` / `"auto"`).
  2. Exact projected-momentum MinSR (`minsr_spring_mu=0.85`) and multi-epoch randomized `streaming_spring` (`spring_epochs >= 3`).
  3. Zero-overhead exact Fubini–Study quantum-fidelity trust-region clipping (`clip_mode="fubini_study"` with `regime="production"` and `regime="cold_start"`).
  4. Automatic device HBM clamping (`recommend_coupled_config`, `make_coupled_vmc_step`, `make_coupled_burnin_fn`, and `coupling_guard`).
- **Autocorrelation-aware evaluation & verified test suite:** Built-in Flyvbjerg–Petersen reblocking (`flyvbjerg_petersen_reblock`) and **26/26 passing unit & regression tests** (`tests/test_core.py`).

---

## Installation

Requires Python $\ge 3.10$ and JAX (`jax>=0.4.25`).

```bash
# Editable install with development & test dependencies (CPU JAX)
pip install -e ".[dev]"

# For NVIDIA CUDA 12 GPUs, install the matching CUDA wheel:
pip install -U "jax[cuda12]"
```

---

## Quickstart: Minimal CPU Reproducibility

Run the bundled non-orthogonal Rock-Salt LiH-8e verification and short VMC optimization:

```bash
python3 examples/reproduce_minimal.py --config configs/minimal_repro.yaml
```

This verifies:
1. Exact antisymmetry and non-orthogonal Bloch periodicity (`~1e-15`).
2. Exact local-energy parity vs. `jax.hessian` autodiff (`~1e-14`).
3. Short `streaming_spring` optimization followed by unclipped Flyvbjerg–Petersen reblocking.

---

## Running Tests

```bash
# Fast invariant & API gate (recommended for quick local checks and CI)
pytest -v -m "not slow" tests/test_core.py

# Full 26-test unit and regression suite
pytest -v tests/test_core.py
```

---

## GPU Benchmark Suite (`benchmarks/`)

The `benchmarks/` directory imports directly from `periodic_nvmc.core` (no duplicate core module) and includes the production GPU benchmark driver plus the 4-stage A100-SXM4-80GB P0/P1 verification suite. See [`benchmarks/README.md`](benchmarks/README.md) for full details.

```bash
# Inspect all 8 jobs in the 4-stage A100 P0/P1 suite without running GPU workloads
python3 benchmarks/run_a100_p0_p1_suite.py --dry-run

# Run machine-precision physical and numerical verification gates
python3 benchmarks/run_production_gpu_benchmark.py verify --coord-block 0 --out-dir ./prod_results/verify
```

---

## Repository Structure

```text
periodic-nvmc-exact/
├── .github/workflows/ci.yml       # Automated fast CI gate + manual full regression workflow
├── .gitignore
├── CITATION.cff                   # Software citation metadata
├── LICENSE                        # MIT License
├── README.md
├── pyproject.toml                 # Package metadata (v0.2.0)
├── periodic_nvmc/
│   ├── __init__.py                # Public API exports
│   └── core.py                    # Canonical Periodic NN-VMC engine (v0.2.0 + P0/P1)
├── configs/
│   └── minimal_repro.yaml         # LiH-8e minimal CPU reproduction config
├── examples/
│   └── reproduce_minimal.py       # Minimal verification & short VMC entrypoint
├── benchmarks/
│   ├── README.md                  # GPU benchmark & A100 P0/P1 runbook
│   ├── paper_ref_baseline.py      # Frozen pre-optimization reference for kernel_ablation
│   ├── run_production_gpu_benchmark.py
│   └── run_a100_p0_p1_suite.py
└── tests/
    └── test_core.py               # 26 unit & regression tests (fast + slow markers)
```

---

## Citation

If you use `periodic-nvmc-exact` in academic work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) or the repository URL: `https://github.com/spirlness/periodic-nvmc-exact`.

---

## License

Released under the [MIT License](LICENSE).
