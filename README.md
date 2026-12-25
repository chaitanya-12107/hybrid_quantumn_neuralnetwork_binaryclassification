# HQNN Adversarial Robustness Research (`hq`)

This workspace contains the finalized **Paper 1** Hybrid Quantum-Classical Neural Network (HQNN) project evaluated on the **official MNIST `0`/`1` dataset** (`12,665` train / `2,115` test), plus multi-dataset benchmarks (`MNIST 0/1, 3/6, 4/9` and `Fashion-MNIST 0/1, 0/6`). All earlier projects and Paper 2 have been removed.

## Project

- **`paper1/`** — **Depolarizing Noise-Aware HQNN** (`RY(z) → circular CNOT → RX·RY·RZ → [Depolarizing p=0.01]`):
  - Original two-stage fine-tuning (`run_experiment.py`) + adaptive attack eval (`eval_adaptive.py`)
  - Controlled 2×2 four-method ablation: `P1-A`, `P1-N`, `P1-C`, `P1-B` (`run_ablation.py`)
  - 5-dataset benchmark vs. `C-adv` (`run_benchmarks.py`)
  - Best model on full MNIST `0`/`1`: **`P1-B`** (`99.91%` clean, `98.82%` FGSM, `86.19%` PGD-10, `82.20%` EOT-PGD, `100.00%` SPSA at `ε=0.30`)

## Shared Resources
- `.venv/` — Shared Python virtual environment (`torch`, `torchvision`, `qiskit`, `qiskit-aer`, `scikit-learn`, `matplotlib`)
- `data/mnist/` & `data/fashion_mnist/` — Official datasets (symlinked by `paper1/data/`)

## Paper 1 — Full MNIST `0`/`1` Results (`[0, 1]` Pixel Space)

| Model | Noise | Adv (`γ=0.5`) | Clean (`2115`) | FGSM `0.08 / 0.20 / 0.30` | PGD-10 `0.08 / 0.20 / 0.30` | EOT-PGD `0.08 / 0.20 / 0.30` | SPSA `0.08 / 0.20 / 0.30` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1-A** | None | No | `99.95%` | `99.53 / 71.49 / 70.50` | `99.53 / 45.34 / 42.88` | `100.0 / 48.80 / 46.60` | `100.0 / 99.40 / 52.00` |
| **P1-N** | Dep `0.01` | No | `99.95%` | `99.34 / 83.26 / 82.46` | `99.15 / 46.15 / 41.61` | `99.60 / 49.40 / 45.40` | `100.0 / 99.80 / 99.20` |
| **P1-C** | None | Yes | `99.91%` | `99.86 / 99.53 / 98.25` | `99.86 / 98.96 / 78.35` | `99.80 / 99.00 / 79.60` | `100.0 / 99.80 / 99.60` |
| **P1-B** | Dep `0.01` | Yes | `99.91%` | `99.86 / 99.43 / 98.82` | `99.81 / 99.01 /` **`86.19`** | `99.80 / 99.00 /` **`82.20`** | **`100.0 / 100.0 / 100.0`** |

## Running Paper 1

```bash
# 2x2 four-method ablation (full MNIST 0/1)
cd /Users/chaitanya/hq/paper1 && ../.venv/bin/python run_ablation.py

# 5-dataset benchmark (MNIST 0/1, 3/6, 4/9 + Fashion-MNIST 0/1, 0/6)
cd /Users/chaitanya/hq/paper1 && ../.venv/bin/python run_benchmarks.py
```
