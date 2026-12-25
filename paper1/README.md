# Paper 1 — Depolarizing Noise-Aware HQNN

Implements the **8-qubit, 6-layer circular-CNOT HQNN** with **depolarizing quantum noise (`p=0.01`)** on the official MNIST `0`/`1` dataset (`12,665` train / `2,115` test).

- **Pipeline:** `PCA(64) [92.32% var] → 128 → 64 → 8 → 8q/6L [RY(z) → CNOT ring → RX·RY·RZ → Depolarizing p=0.01] → Linear(8, 2)` (`17,258` total params, `144` quantum params)

## Files
- `src/quantum.py`, `src/model.py`, `src/data.py` — Core implementation
- `run_experiment.py` — Original two-stage training (12 ep ideal → 4 ep `p=0.01` + 30% FGSM `ε=0.04`) + Classical MLP controls
- `eval_adaptive.py` — PGD-10, EOT-PGD, and SPSA evaluation on `stage1_ideal.pt` and `stage2_noise_aware.pt`
- `run_ablation.py` — Controlled 2×2 four-method ablation (`P1-A`, `P1-N`, `P1-C`, `P1-B`)
- `checkpoints/` — `stage1_ideal.pt`, `stage2_noise_aware.pt`, `p1_a.pt`, `p1_n.pt`, `p1_c.pt`, `p1_b.pt`
- `outputs/` — `results.json`, `adaptive_attacks.json`, `training_curves.png`, `robustness_comparison.png`, and `ablation_4models/{results.json, p1_ablation_eps020.png, paper1_vs_paper2_eps030.png}`

## Key Results (`[0, 1]` Pixel Space)

### 2×2 Four-Method Ablation (`8` epochs, `γ=0.5`, `PGD-5` at `ε=0.20`)
| Model | Depolarizing (`p=0.01`) | Adv (`γ=0.5`) | Clean (`2115`) | FGSM `0.08 / 0.20 / 0.30` | PGD-10 `0.08 / 0.20 / 0.30` | EOT-PGD `0.08 / 0.20 / 0.30` | SPSA `0.08 / 0.20 / 0.30` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1-A** | No | No | `99.95%` | `99.53 / 71.49 / 70.50` | `99.53 / 45.34 / 42.88` | `100.0 / 48.80 / 46.60` | `100.0 / 99.40 / 52.00` |
| **P1-N** | Yes | No | `99.95%` | `99.34 / 83.26 / 82.46` | `99.15 / 46.15 / 41.61` | `99.60 / 49.40 / 45.40` | `100.0 / 99.80 / 99.20` |
| **P1-C** | No | Yes | `99.91%` | `99.86 / 99.53 / 98.25` | `99.86 / 98.96 / 78.35` | `99.80 / 99.00 / 79.60` | `100.0 / 99.80 / 99.60` |
| **P1-B** | Yes | Yes | `99.91%` | `99.86 / 99.43 / 98.82` | `99.81 / 99.01 /` **`86.19`** | `99.80 / 99.00 /` **`82.20`** | **`100.0 / 100.0 / 100.0`** |

### Original Two-Stage Run (`outputs/results.json`, `outputs/adaptive_attacks.json`)
- **Stage 1 (Ideal):** Clean `99.95%`, FGSM `0.08/0.20/0.30`: `99.48/77.92/77.21%`, PGD-10: `99.48/45.39/42.03%`, EOT-PGD: `100.0/48.80/46.00%`, SPSA: `100.0/99.80/54.60%`
- **Stage 2 (`p=0.01` + 30% FGSM FT):** Clean `99.91%`, FGSM `0.08/0.20/0.30`: `99.43/87.94/84.11%`, PGD-10: `99.57/48.94/46.48%`, EOT-PGD: `100.0/50.00/49.20%`, SPSA: `100.0/100.0/99.80%`
- **Classical MLP (matched, clean):** Clean `99.91%`, FGSM `0.08/0.20/0.30`: `99.57/84.63/27.00%`, PGD-7: `99.53/78.20/23.64%`
