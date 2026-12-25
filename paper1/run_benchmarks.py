"""Multi-dataset benchmark for Paper 1 (hq/paper1): P1-A, P1-C, P1-B, and fair C-adv.

Datasets tested (official train/test splits, train-only PCA-64):
  1. MNIST 3 vs 6              (classic pair from Lu et al., Phys. Rev. Research 2020)
  2. MNIST 4 vs 9              (classic hard handwritten digit pair)
  3. Fashion-MNIST 0 vs 1      (T-shirt/top vs Trouser)
  4. Fashion-MNIST 0 vs 6      (T-shirt/top vs Shirt — famously hard)
  (Plus MNIST 0 vs 1 reused from outputs/ablation_4models/results.json + C-adv trained fresh!)

All attacks operate end-to-end in [0, 1] pixel space:
  - Clean (Acc, AUC, F1)
  - FGSM    at eps in {0.08, 0.20, 0.30}
  - PGD-10  at eps in {0.08, 0.20, 0.30}
  - EOT-PGD at eps in {0.08, 0.20, 0.30} (10 steps, 6 stochastic draws)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from src.model import PaperHQNN

EPOCHS = 8
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
DEP_P = 0.01
GAMMA = 0.5
TRAIN_EPS = 0.20
TRAIN_PGD_STEPS = 5
TRAIN_PGD_ALPHA = 0.06
EVAL_EPS_LIST = [0.08, 0.20, 0.30]
EVAL_PGD_STEPS = 10
EOT_SAMPLES = 6
NOISY_EVAL_TRAJ = 5
MAX_TRAIN = 3000
MAX_TEST = 400
N_EOT = 200
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _xavier(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


class ClassicalMLP(nn.Module):
    """Parameter-matched classical baseline (17,274 params) for fair C-adv control."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 8),
            nn.Linear(8, 16), nn.ReLU(),
            nn.Linear(16, 2),
        )
        self.net.apply(_xavier)

    def forward(self, x_pca: torch.Tensor, n_trajectories: int = 1) -> torch.Tensor:
        return self.net(x_pca)


class PixelWrapper(nn.Module):
    def __init__(self, base: nn.Module, pca_mean: torch.Tensor, pca_comp: torch.Tensor, eval_traj: int = 1) -> None:
        super().__init__()
        self.base = base
        self.eval_traj = eval_traj
        self.register_buffer("pca_mean", pca_mean.float())
        self.register_buffer("pca_comp", pca_comp.float())

    def forward(self, x_img: torch.Tensor, n_traj: int | None = None) -> torch.Tensor:
        flat = x_img.view(x_img.size(0), -1)
        x_pca = torch.matmul(flat - self.pca_mean, self.pca_comp.T)
        t = self.eval_traj if n_traj is None else n_traj
        return self.base(x_pca, n_trajectories=t)


def load_binary_dataset(kind: str, pair: tuple[int, int], max_train: int = MAX_TRAIN, max_test: int = MAX_TEST, seed: int = SEED):
    c0, c1 = pair
    if kind == "mnist":
        tr = datasets.MNIST(root="data/mnist", train=True, download=False)
        te = datasets.MNIST(root="data/mnist", train=False, download=False)
    elif kind == "fashion":
        tr = datasets.FashionMNIST(root="data/fashion_mnist", train=True, download=False)
        te = datasets.FashionMNIST(root="data/fashion_mnist", train=False, download=False)
    else:
        raise ValueError(kind)

    tr_m = (tr.targets == c0) | (tr.targets == c1)
    te_m = (te.targets == c0) | (te.targets == c1)
    x_tr_all = (tr.data[tr_m].float() / 255.0).view(-1, 784)
    y_tr_all = (tr.targets[tr_m] == c1).long()
    x_te_all = (te.data[te_m].float() / 255.0).view(-1, 784)
    y_te_all = (te.targets[te_m] == c1).long()

    pca = PCA(n_components=64, random_state=42)
    pca.fit(x_tr_all.numpy())
    var = float(pca.explained_variance_ratio_.sum())

    rng = np.random.default_rng(seed)
    def sub(x, y, cap):
        if cap is None or cap >= len(y):
            return x, y
        i0 = rng.choice(np.where(y.numpy() == 0)[0], size=cap // 2, replace=False)
        i1 = rng.choice(np.where(y.numpy() == 1)[0], size=cap - cap // 2, replace=False)
        idx = np.concatenate([i0, i1])
        rng.shuffle(idx)
        return x[idx], y[idx]

    x_tr, y_tr = sub(x_tr_all, y_tr_all, max_train)
    x_te, y_te = sub(x_te_all, y_te_all, max_test)
    return {
        "x_train": x_tr, "y_train": y_tr,
        "x_test": x_te, "y_test": y_te,
        "n_full_train": len(y_tr_all), "n_full_test": len(y_te_all),
        "pca_mean": torch.from_numpy(pca.mean_.astype(np.float32)),
        "pca_comp": torch.from_numpy(pca.components_.astype(np.float32)),
        "pca_var": var,
    }


def fgsm(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    xa = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(xa, n_traj=1), y)
    return (xa.detach() + eps * torch.autograd.grad(loss, xa)[0].sign()).clamp(0.0, 1.0)


def pgd(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, eps: float, alpha: float, steps: int) -> torch.Tensor:
    xa = (x.detach() + torch.empty_like(x).uniform_(-eps, eps)).clamp(0.0, 1.0)
    for _ in range(steps):
        xa.requires_grad_(True)
        loss = F.cross_entropy(model(xa, n_traj=1), y)
        g = torch.autograd.grad(loss, xa)[0]
        with torch.no_grad():
            xa = (x + (xa + alpha * g.sign() - x).clamp(-eps, eps)).clamp(0.0, 1.0)
    return xa.detach()


def eot_pgd(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, eps: float, alpha: float, steps: int, samples: int) -> torch.Tensor:
    xa = (x.detach() + torch.empty_like(x).uniform_(-eps, eps)).clamp(0.0, 1.0)
    for _ in range(steps):
        tot = torch.zeros_like(x)
        for _ in range(samples):
            xs = xa.detach().requires_grad_(True)
            loss = F.cross_entropy(model(xs, n_traj=1), y)
            tot = tot + torch.autograd.grad(loss, xs)[0].detach()
        with torch.no_grad():
            xa = (x + (xa + alpha * (tot / float(samples)).sign() - x).clamp(-eps, eps)).clamp(0.0, 1.0)
    return xa.detach()


def eval_model(model: PixelWrapper, x_te: torch.Tensor, y_te: torch.Tensor) -> dict:
    model.eval()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(x_te), 128):
            probs_all.append(F.softmax(model(x_te[i : i + 128]), dim=-1).numpy())
    probs = np.vstack(probs_all)
    preds = probs.argmax(axis=1)
    yt = y_te.numpy()
    clean = {
        "acc": float((preds == yt).mean()) * 100.0,
        "auc": float(roc_auc_score(yt, probs[:, 1])),
        "f1": float(f1_score(yt, preds, zero_division=0)),
    }

    attacks: dict = {"fgsm": {}, "pgd": {}, "eot_pgd": {}}
    xs, ys = x_te[:N_EOT], y_te[:N_EOT]
    for eps in EVAL_EPS_LIST:
        alpha = eps / 4.0
        for name, fn, tx, ty, bs in [
            ("fgsm", lambda xb, yb: fgsm(model, xb, yb, eps), x_te, y_te, 128),
            ("pgd", lambda xb, yb: pgd(model, xb, yb, eps, alpha, EVAL_PGD_STEPS), x_te, y_te, 128),
            ("eot_pgd", lambda xb, yb: eot_pgd(model, xb, yb, eps, alpha, EVAL_PGD_STEPS, EOT_SAMPLES), xs, ys, 64),
        ]:
            ok = 0
            for i in range(0, len(tx), bs):
                xb, yb = tx[i : i + bs], ty[i : i + bs]
                xa = fn(xb, yb)
                with torch.no_grad():
                    ok += int(model(xa).argmax(dim=-1).eq(yb).sum().item())
            attacks[name][str(eps)] = ok / len(tx) * 100.0
    return {"clean": clean, "attacks": attacks}


def save_chart(all_results: dict, out_path: Path) -> None:
    ds_keys = list(all_results.keys())
    models = ["P1-A", "P1-C", "P1-B", "C-adv"]
    labels = ["P1-A (no noise, clean)", "P1-C (no noise, PGD)", "P1-B (dep 0.01 + PGD)", "C-adv (Classical + PGD)"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    x = np.arange(len(ds_keys))
    w = 0.19
    pretty = [k.replace("_", " ").replace("fmnist", "Fashion").replace("mnist", "MNIST") for k in ds_keys]

    # Left: Clean accuracy
    for i, (m, lab) in enumerate(zip(models, labels)):
        vals = [all_results[d]["models"][m]["clean"]["acc"] for d in ds_keys]
        bars = axes[0].bar(x + (i - 1.5) * w, vals, w, label=lab)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=6, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pretty, rotation=15, fontsize=8.5)
    axes[0].set_ylim(50, 110)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Clean Accuracy Across Benchmark Datasets")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower left")

    # Right: EOT-PGD at eps=0.20
    for i, (m, lab) in enumerate(zip(models, labels)):
        vals = [all_results[d]["models"][m]["attacks"]["eot_pgd"]["0.2"] for d in ds_keys]
        bars = axes[1].bar(x + (i - 1.5) * w, vals, w, label=lab)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}", ha="center", fontsize=6.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pretty, rotation=15, fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("EOT-PGD Accuracy (%) at ε = 0.20")
    axes[1].set_title("Adaptive EOT-PGD Robustness (ε = 0.20) Across Datasets")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = Path("outputs/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("mnist_0v1", "mnist", (0, 1)),
        ("mnist_3v6", "mnist", (3, 6)),
        ("mnist_4v9", "mnist", (4, 9)),
        ("fmnist_0v1", "fashion", (0, 1)),
        ("fmnist_0v6", "fashion", (0, 6)),
    ]

    all_results: dict = {}
    for dkey, kind, pair in specs:
        data = load_binary_dataset(kind, pair)
        print(
            f"\n==================== {dkey} ({len(data['y_train'])}/{data['n_full_train']} train, "
            f"{len(data['y_test'])}/{data['n_full_test']} test, PCA var={data['pca_var']*100:.2f}%) ===================="
        )
        pm, pc = data["pca_mean"], data["pca_comp"]
        x_tr, y_tr = data["x_train"], data["y_train"]
        x_te, y_te = data["x_test"], data["y_test"]

        model_specs = [
            ("P1-A", False, False, lambda: PaperHQNN(64, 8, 6, depolarizing_p=0.0)),
            ("P1-C", False, True,  lambda: PaperHQNN(64, 8, 6, depolarizing_p=0.0)),
            ("P1-B", True,  True,  lambda: PaperHQNN(64, 8, 6, depolarizing_p=DEP_P)),
            ("C-adv", False, True, lambda: ClassicalMLP()),
        ]

        d_out = {"pca_var": data["pca_var"], "n_train": len(y_tr), "n_test": len(y_te), "models": {}}
        for mname, is_noisy, use_adv, builder in model_specs:
            set_seed(SEED)
            loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
            base = builder()
            model = PixelWrapper(base, pm, pc, eval_traj=(NOISY_EVAL_TRAJ if is_noisy else 1))
            opt = torch.optim.Adam(base.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            t0 = time.perf_counter()

            for _ in range(EPOCHS):
                for xb, yb in loader:
                    if use_adv:
                        model.eval()
                        x_adv = pgd(model, xb, yb, TRAIN_EPS, TRAIN_PGD_ALPHA, TRAIN_PGD_STEPS)
                        model.train()
                        opt.zero_grad()
                        loss = (1.0 - GAMMA) * F.cross_entropy(model(xb, n_traj=1), yb) + GAMMA * F.cross_entropy(model(x_adv, n_traj=1), yb)
                    else:
                        model.train()
                        opt.zero_grad()
                        loss = F.cross_entropy(model(xb, n_traj=1), yb)
                    loss.backward()
                    opt.step()

            t_sec = time.perf_counter() - t0
            ev = eval_model(model, x_te, y_te)
            ev["train_seconds"] = t_sec
            d_out["models"][mname] = ev
            print(
                f"  [{mname:5s}] clean={ev['clean']['acc']:5.1f}% | AUC={ev['clean']['auc']:.4f} | "
                f"FGSM(.08/.2/.3)={ev['attacks']['fgsm']['0.08']:.1f}/{ev['attacks']['fgsm']['0.2']:.1f}/{ev['attacks']['fgsm']['0.3']:.1f}% | "
                f"PGD10={ev['attacks']['pgd']['0.08']:.1f}/{ev['attacks']['pgd']['0.2']:.1f}/{ev['attacks']['pgd']['0.3']:.1f}% | "
                f"EOT={ev['attacks']['eot_pgd']['0.08']:.1f}/{ev['attacks']['eot_pgd']['0.2']:.1f}/{ev['attacks']['eot_pgd']['0.3']:.1f}% | {t_sec:.1f}s"
            )

        all_results[dkey] = d_out

    (out_dir / "results.json").write_text(json.dumps(all_results, indent=2))
    save_chart(all_results, out_dir / "datasets_comparison.png")
    print(f"\nSaved multi-dataset benchmarks to {out_dir}/")


if __name__ == "__main__":
    main()
