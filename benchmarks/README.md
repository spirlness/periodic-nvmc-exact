# GPU Production Benchmark Suite (`benchmarks/`)

This directory provides the production GPU benchmarking and A100-SXM4-80GB verification drivers for `periodic-nvmc-exact` (v0.2.0). All drivers import directly from `periodic_nvmc.core`, eliminating duplicate core files.

## Files

| File | Description |
| :--- | :--- |
| `run_production_gpu_benchmark.py` | Full production benchmark CLI supporting `env`, `verify`, `precision`, `vram_scaling`, `folx_compare`, `kernel_ablation`, `train`, `multigpu`, and `all` |
| `run_a100_p0_p1_suite.py` | 4-stage A100-SXM4-80GB orchestrator covering subprocess-isolated VRAM scaling (single-buffer MinSR vs. streaming optimizers), 20-step precision gates (including Gram-only TF32), LiH-108e/128e HBM closure, and HEG-14e / `folx` 1024-walker regression checks |
| `paper_ref_baseline.py` | Frozen pre-optimization reference baseline used solely by `kernel_ablation` for matched-wavefunction throughput and memory comparisons |

## Recommended GPU Environment

```bash
pip install -e ".[dev]"
pip install -U "jax[cuda12]" folx

# Disable XLA pre-allocation for accurate peak VRAM reporting and enable persistent JIT cache
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=./xla_cache_prod
```

## Quick Commands

### 1. Dry-Run the 4-Stage A100 P0/P1 Verification Suite

```bash
python3 benchmarks/run_a100_p0_p1_suite.py --dry-run
```

### 2. Run Stage 1 + Stage 2 (LiH-64e Single-Buffer MinSR HBM & Gram-Only TF32 Gate)

```bash
python3 benchmarks/run_a100_p0_p1_suite.py \
  --stages 1,2 \
  --xla-cache ./xla_cache_a100_p0p1 \
  --out-dir ./a100_p0_p1_results
```

### 3. Run Stage 3 + Stage 4 (LiH-108e/128e Closure & HEG-14e / `folx` Regression)

```bash
python3 benchmarks/run_a100_p0_p1_suite.py \
  --stages 3,4 \
  --xla-cache ./xla_cache_a100_p0p1 \
  --out-dir ./a100_p0_p1_results
```

### 4. Standalone Machine-Precision Gate & Production Training

```bash
# Physical, operator, and v0.2.0 coupled-algorithm machine-precision verification
python3 benchmarks/run_production_gpu_benchmark.py verify \
  --coord-block 0 --out-dir ./prod_results/verify

# Production-width Rock-Salt LiH-32e training with coupled regime defaults
python3 benchmarks/run_production_gpu_benchmark.py train \
  --system lih-32e --arch prod --mode mixed_fp32 \
  --coupled-regime production --out-dir ./prod_results/lih32e_train
```

## Architecture & System Presets

- **Architectures (`--arch`)**: `tiny`, `toy`, `medium` ($d_1=128, d_2=32, N_{\text{det}}=8, L=3$), `prod` ($d_1=256, d_2=32, N_{\text{det}}=16, L=4$, spin-split).
- **Systems (`--system`)**: Rock-Salt LiH (`lih-4e`, `lih-8e`, `lih-16e`, `lih-32e`, `lih-64e`, `lih-108e`, `lih-128e`), 3D HEG (`heg-14e`, `heg-54e`, `heg-66e`, `heg-114e`), 1D H-chain (`hchain-12e`, `hchain-24e`).
