# Hybrid Quantum-Classical Neural Network for Binary Classification

An 8-qubit, 6-layer Hybrid Quantum-Classical Neural Network (HQNN) tested for adversarial robustness under depolarizing quantum noise and PGD adversarial training on MNIST and Fashion-MNIST.

## Architecture

```mermaid
flowchart LR
    A["Image (28×28)"] --> B["PCA (64)"]
    B --> C["Linear 64→128→64→8 (ReLU)"]
    C --> D["8-Qubit PQC × 6 Layers<br/>RY(z) → CNOT ring → RX·RY·RZ → Depolarizing (p=0.01)"]
    D --> E["Pauli-Z Expectations (8)"]
    E --> F["Linear 8→2"]
```

- **Total params:** `17,258` (`144` quantum params)
- **Dataset:** Official MNIST `0`/`1` (`12,665` train / `2,115` test), plus 5-dataset benchmark (`MNIST 0/1, 3/6, 4/9`, `Fashion-MNIST 0/1, 0/6`)
- **Attacks:** `[0, 1]` pixel-space FGSM, PGD-10, EOT-PGD (`6` draws), and SPSA

## Main Results (`MNIST 0/1`, Full `12,665` Train / `2,115` Test)

| Model | Noise (`p=0.01`) | Adv (`PGD-5 γ=0.5`) | Clean | FGSM `.08 / .20 / .30` | PGD-10 `.08 / .20 / .30` | EOT-PGD `.08 / .20 / .30` | SPSA `.08 / .20 / .30` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1-A** | No | No | `99.95%` | `99.53 / 71.49 / 70.50` | `99.53 / 45.34 / 42.88` | `100.0 / 48.80 / 46.60` | `100.0 / 99.40 / 52.00` |
| **P1-N** | Yes | No | `99.95%` | `99.34 / 83.26 / 82.46` | `99.15 / 46.15 / 41.61` | `99.60 / 49.40 / 45.40` | `100.0 / 99.80 / 99.20` |
| **P1-C** | No | Yes | `99.91%` | `99.86 / 99.53 / 98.25` | `99.86 / 98.96 / 78.35` | `99.80 / 99.00 / 79.60` | `100.0 / 99.80 / 99.60` |
| **P1-B** | Yes | Yes | `99.91%` | `99.86 / 99.43 / 98.82` | `99.81 / 99.01 /` **`86.19`** | `99.80 / 99.00 /` **`82.20`** | **`100.0 / 100.0 / 100.0`** |

*(Clean, FGSM, PGD-10 on all `2,115` test images; EOT-PGD & SPSA on `500` balanced test images.)*

![2x2 Ablation at eps=0.20](paper1/outputs/ablation_4models/p1_ablation_eps020.png)

## Two-Stage Fine-Tuning & Classical Controls (`2,115` Test)

| Model | Params | Clean | FGSM `.08 / .20 / .30` | PGD-7 `.08 / .20 / .30` |
| --- | :---: | :---: | :---: | :---: |
| Stage 1 (ideal, 12 ep) | `17,258` | `99.95%` | `99.48 / 77.92 / 77.21` | `99.48 / 77.12 / 74.89` |
| Stage 2 (`p=0.01` + 30% FGSM FT) | `17,258` | `99.91%` | `99.43 / 87.94 / 84.11` | `99.15 / 75.56 / 75.89` |
| Classical MLP (matched, clean) | `17,274` | `99.91%` | `99.57 / 84.63 / 27.00` | `99.53 / 78.20 / 23.64` |

![Two-stage FGSM and PGD-7 comparison](paper1/outputs/robustness_comparison.png)

![Two-stage training curves](paper1/outputs/training_curves.png)

## 5-Dataset Benchmark (`3,000` Train / `400` Test, EOT-PGD `ε=0.30`)

| Dataset | P1-A | C-adv (Classical) | P1-C | P1-B |
| --- | :---: | :---: | :---: | :---: |
| MNIST `0 vs 1` | `40.5%` | `63.5%` | **`67.5%`** | `66.0%` |
| MNIST `3 vs 6` | `32.0%` | `34.5%` | `41.5%` | **`51.0%`** |
| MNIST `4 vs 9` | `8.5%` | `6.5%` | **`37.5%`** | `8.0%` |
| Fashion `0 vs 1` | `2.5%` | `15.5%` | **`49.0%`** | `28.0%` |
| Fashion `0 vs 6` | `14.5%` | `11.5%` | **`50.0%`** | `38.5%` |

![Multi-dataset comparison](paper1/outputs/benchmarks/datasets_comparison.png)

## Notes

- **Noise alone gives gradient masking:** `P1-N` looks strong on FGSM (`82.5%`) and SPSA (`99.2%`), but drops to `45.4%` under adaptive EOT-PGD at `ε=0.30` (worse than `P1-A` at `46.6%`).
- **Adversarial training drives the real robustness:** `P1-C` jumps EOT-PGD at `ε=0.30` from `46.6% → 79.6%`. Adding `p=0.01` depolarizing noise (`P1-B`) adds `+2.6%` EOT-PGD and `+7.8%` PGD-10 on MNIST `0/1`, while `P1-C` leads `4/5` datasets on harder pairs.
- **Quantum vs. classical:** Under strong pixel attacks (`ε=0.30`), both quantum adversarially trained models beat `C-adv` on all `5` datasets (`+4.0%` to `+38.5%`), though CPU simulation takes ~`100×` longer to train.
- **Attack space matters:** PCA-64 values span `[-9.08, 6.23]`, so `ε=0.08` in PCA space barely moves the model (`~99.8%`). Real robustness testing must run end-to-end in `[0, 1]` pixel space.

## Run

```bash
pip install -r requirements.txt
cd paper1
python run_ablation.py      # 2x2 ablation on full MNIST 0/1
python run_benchmarks.py    # 5-dataset benchmark vs C-adv
python run_experiment.py    # two-stage training + MLP controls
```
