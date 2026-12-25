# paper1

Core code, scripts, trained weights, and outputs for the 8-qubit / 6-layer depolarizing HQNN experiments.

- `src/` — `data.py` (MNIST loader + PCA-64), `quantum.py` (`PaperPQC`), `model.py` (`PaperHQNN` & MLPs)
- `run_experiment.py` — two-stage training + classical MLP baselines
- `eval_adaptive.py` — PGD-10, EOT-PGD, and SPSA evaluation on saved checkpoints
- `run_ablation.py` — 2×2 ablation (`P1-A`, `P1-N`, `P1-C`, `P1-B`)
- `run_benchmarks.py` — 5-dataset benchmark (`MNIST` & `Fashion-MNIST`)
- `checkpoints/` — saved `.pt` weights
- `outputs/` — JSON metrics and PNG plots

See the root [README.md](../README.md) for architecture diagrams, tables, and charts.
