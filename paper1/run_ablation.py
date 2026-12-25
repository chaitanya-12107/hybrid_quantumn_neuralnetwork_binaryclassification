"""Controlled 2x2 four-method ablation for Paper 1 (hqnn_paper_naft).

Matches Paper 2 (/Users/chaitanya/noise_layers) training & attack protocol exactly,
using Paper 1's architecture (RY(z) -> circular CNOT -> RX*RY*RZ -> [Depolarizing p=0.01]):

  P1-A : depolarizing_p=0.00, adv_train=False  (Clean noiseless baseline)
  P1-N : depolarizing_p=0.01, adv_train=False  (Depolarizing noise only)
  P1-C : depolarizing_p=0.00, adv_train=True   (PGD adv training gamma=0.5 only)
  P1-B : depolarizing_p=0.01, adv_train=True   (Combined depolarizing noise + PGD gamma=0.5)

Evaluation in [0, 1] pixel space across eps in {0.08, 0.20, 0.30}:
  - Clean, FGSM, PGD-10 on all 2,115 official MNIST 0/1 test images
  - EOT-PGD (10 steps, 6 draws) and SPSA (20 steps, 16 samples) on exact same 500 balanced subset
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
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_mnist01_pca
from src.model import PaperHQNN

# Training hyperparameters (matched verbatim to Paper 2)
EPOCHS = 8
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
DEP_P = 0.01
GAMMA = 0.5
TRAIN_EPS = 0.20
TRAIN_PGD_STEPS = 5
TRAIN_PGD_ALPHA = 0.06
SEED = 42

# Evaluation hyperparameters (matched verbatim to Paper 2)
EVAL_EPS_LIST = [0.08, 0.20, 0.30]
EVAL_PGD_STEPS = 10
EOT_SAMPLES = 6
SPSA_STEPS = 20
SPSA_SAMPLES = 16
N_ADAPTIVE_EVAL = 500
NOISY_EVAL_TRAJ = 5


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def balanced_subset_indices(y: torch.Tensor, n: int, seed: int = 123) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    yn = y.numpy()
    i0 = rng.choice(np.where(yn == 0)[0], size=n // 2, replace=False)
    i1 = rng.choice(np.where(yn == 1)[0], size=n - n // 2, replace=False)
    idx = np.concatenate([i0, i1])
    rng.shuffle(idx)
    return torch.from_numpy(idx)


class PixelWrapper(nn.Module):
    """Differentiable [0, 1] pixel (B, 784) -> PCA(64) -> PaperHQNN wrapper."""

    def __init__(self, base: PaperHQNN, pca_mean: torch.Tensor, pca_comp: torch.Tensor, eval_traj: int = 1) -> None:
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


def fgsm_attack(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    xa = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(xa, n_traj=1), y)
    grad = torch.autograd.grad(loss, xa)[0]
    return (xa.detach() + eps * grad.sign()).clamp(0.0, 1.0)


def pgd_attack(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, eps: float, alpha: float, steps: int = 10) -> torch.Tensor:
    xa = (x.detach() + torch.empty_like(x).uniform_(-eps, eps)).clamp(0.0, 1.0)
    for _ in range(steps):
        xa.requires_grad_(True)
        loss = F.cross_entropy(model(xa, n_traj=1), y)
        grad = torch.autograd.grad(loss, xa)[0]
        with torch.no_grad():
            xa = xa + alpha * grad.sign()
            xa = (x + (xa - x).clamp(-eps, eps)).clamp(0.0, 1.0)
    return xa.detach()


def eot_pgd_attack(
    model: PixelWrapper,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int = 10,
    eot_samples: int = 6,
) -> torch.Tensor:
    xa = (x.detach() + torch.empty_like(x).uniform_(-eps, eps)).clamp(0.0, 1.0)
    for _ in range(steps):
        total_grad = torch.zeros_like(x)
        for _ in range(eot_samples):
            xs = xa.detach().requires_grad_(True)
            loss = F.cross_entropy(model(xs, n_traj=1), y)
            total_grad = total_grad + torch.autograd.grad(loss, xs)[0].detach()
        avg_grad = total_grad / float(eot_samples)
        with torch.no_grad():
            xa = xa + alpha * avg_grad.sign()
            xa = (x + (xa - x).clamp(-eps, eps)).clamp(0.0, 1.0)
    return xa.detach()


def spsa_attack(
    model: PixelWrapper,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    steps: int = 20,
    samples: int = 16,
    delta: float = 0.05,
) -> torch.Tensor:
    step_size = (eps / max(steps, 1)) * 2.0
    xa = x.detach().clone()
    with torch.no_grad():
        for _ in range(steps):
            grad_est = torch.zeros_like(x)
            for _ in range(samples):
                v = torch.randint(0, 2, x.shape, device=x.device, dtype=x.dtype) * 2.0 - 1.0
                xp = (xa + delta * v).clamp(0.0, 1.0)
                xm = (xa - delta * v).clamp(0.0, 1.0)
                lp = F.cross_entropy(model(xp, n_traj=1), y, reduction="none")
                lm = F.cross_entropy(model(xm, n_traj=1), y, reduction="none")
                diff = ((lp - lm) / (2.0 * delta)).unsqueeze(-1)
                grad_est = grad_est + diff * v
            grad_est = grad_est / float(samples)
            xa = xa + step_size * grad_est.sign()
            xa = (x + (xa - x).clamp(-eps, eps)).clamp(0.0, 1.0)
    return xa.detach()


def eval_clean(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, bs: int = 128) -> dict:
    model.eval()
    probs_all, preds_all = [], []
    loss_sum = 0.0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb, yb = x[i : i + bs], y[i : i + bs]
            logits = model(xb)
            loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
            p = F.softmax(logits, dim=-1)
            probs_all.append(p[:, 1].numpy())
            preds_all.append(p.argmax(dim=-1).numpy())
    probs1 = np.concatenate(probs_all)
    preds = np.concatenate(preds_all)
    yt = y.numpy()
    return {
        "acc": float((preds == yt).mean()) * 100.0,
        "loss": loss_sum / len(x),
        "auc": float(roc_auc_score(yt, probs1)),
        "f1": float(f1_score(yt, preds, zero_division=0)),
    }


def eval_attack(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, attack: str, eps: float, bs: int = 128) -> float:
    model.eval()
    ok = 0
    alpha = eps / 4.0
    for i in range(0, len(x), bs):
        xb, yb = x[i : i + bs], y[i : i + bs]
        if attack == "fgsm":
            xa = fgsm_attack(model, xb, yb, eps=eps)
        elif attack == "pgd":
            xa = pgd_attack(model, xb, yb, eps=eps, alpha=alpha, steps=EVAL_PGD_STEPS)
        elif attack == "eot_pgd":
            xa = eot_pgd_attack(model, xb, yb, eps=eps, alpha=alpha, steps=EVAL_PGD_STEPS, eot_samples=EOT_SAMPLES)
        elif attack == "spsa":
            xa = spsa_attack(model, xb, yb, eps=eps, steps=SPSA_STEPS, samples=SPSA_SAMPLES, delta=0.05)
        else:
            raise ValueError(attack)
        with torch.no_grad():
            ok += int(model(xa).argmax(dim=-1).eq(yb).sum().item())
    return (ok / len(x)) * 100.0


def save_plots(p1_results: dict, p2_results: dict | None, out_dir: Path) -> None:
    # 1) Paper 1 2x2 ablation at eps=0.20
    models = ["P1-A", "P1-N", "P1-C", "P1-B"]
    labels = {
        "P1-A": "P1-A (p=0, clean)",
        "P1-N": "P1-N (p=0.01, clean)",
        "P1-C": "P1-C (p=0, adv γ=0.5)",
        "P1-B": "P1-B (p=0.01, adv γ=0.5)",
    }
    cats = ["Clean", "FGSM\nε=0.20", "PGD-10\nε=0.20", "EOT-PGD\nε=0.20", "SPSA\nε=0.20"]
    x = np.arange(len(cats))
    w = 0.19
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, m in enumerate(models):
        r = p1_results[m]
        vals = [
            r["clean"]["acc"],
            r["attacks"]["fgsm"]["0.2"],
            r["attacks"]["pgd"]["0.2"],
            r["attacks"]["eot_pgd"]["0.2"],
            r["attacks"]["spsa"]["0.2"],
        ]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=labels[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Paper 1 — 2×2 Ablation at ε = 0.20 (Depolarizing p=0.01 vs PGD γ=0.5)")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "p1_ablation_eps020.png", dpi=150)
    plt.close(fig)

    # 2) All 8 models head-to-head at ε=0.30 (EOT-PGD & PGD-10 & FGSM)
    if p2_results:
        all_names = ["P1-A", "P1-N", "P1-C", "P1-B", "Q-A", "Q-N", "Q-C", "Q-B"]
        combined = {**p1_results, **p2_results}
        x2 = np.arange(len(all_names))
        w2 = 0.26
        fig, ax = plt.subplots(figsize=(12.5, 5))
        fgsm30 = [combined[k]["attacks"]["fgsm"]["0.3"] for k in all_names]
        pgd30 = [combined[k]["attacks"]["pgd"]["0.3"] for k in all_names]
        eot30 = [combined[k]["attacks"]["eot_pgd"]["0.3"] for k in all_names]
        ax.bar(x2 - w2, fgsm30, w2, label="FGSM ε=0.30")
        ax.bar(x2, pgd30, w2, label="PGD-10 ε=0.30")
        ax.bar(x2 + w2, eot30, w2, label="EOT-PGD ε=0.30")
        for i in range(len(all_names)):
            ax.text(x2[i] - w2, fgsm30[i] + 1, f"{fgsm30[i]:.1f}", ha="center", fontsize=6.5)
            ax.text(x2[i], pgd30[i] + 1, f"{pgd30[i]:.1f}", ha="center", fontsize=6.5)
            ax.text(x2[i] + w2, eot30[i] + 1, f"{eot30[i]:.1f}", ha="center", fontsize=6.5)
        ax.axvline(3.5, color="gray", linestyle="--", alpha=0.6)
        ax.set_xticks(x2)
        ax.set_xticklabels(all_names)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Paper 1 (Depolarizing) vs Paper 2 (Trainable RY β) — Heavy Attacks at ε = 0.30")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "paper1_vs_paper2_eps030.png", dpi=150)
        plt.close(fig)


def main() -> None:
    out_dir = Path("outputs/ablation_4models")
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)

    data = load_mnist01_pca("data/mnist", n_components=64)
    x_tr = data["x_train_img"].view(-1, 784)
    y_tr = data["y_train"]
    x_te = data["x_test_img"].view(-1, 784)
    y_te = data["y_test"]
    pca_mean, pca_comp = data["pca_mean"], data["pca_components"]

    sub_idx = balanced_subset_indices(y_te, N_ADAPTIVE_EVAL, seed=123)
    x_sub, y_sub = x_te[sub_idx], y_te[sub_idx]

    specs = [
        ("P1-A", 0.0,   False, "Paper 1 Baseline (p=0.0, clean)"),
        ("P1-N", DEP_P, False, "Paper 1 Noise-only (p=0.01, clean)"),
        ("P1-C", 0.0,   True,  "Paper 1 Adv-only (p=0.0, PGD γ=0.5)"),
        ("P1-B", DEP_P, True,  "Paper 1 Combined (p=0.01, PGD γ=0.5)"),
    ]

    results: dict = {}

    for name, p_dep, use_adv, desc in specs:
        print(f"\n================ {name}: {desc} ================")
        set_seed(SEED)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
        base = PaperHQNN(in_features=64, n_qubits=8, n_layers=6, depolarizing_p=p_dep)
        eval_traj = NOISY_EVAL_TRAJ if p_dep > 0.0 else 1
        model = PixelWrapper(base, pca_mean, pca_comp, eval_traj=eval_traj)
        optimizer = torch.optim.Adam(base.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        history = []
        t0 = time.perf_counter()
        for ep in range(1, EPOCHS + 1):
            ep_t0 = time.perf_counter()
            running = 0.0
            for xb, yb in loader:
                if use_adv:
                    model.eval()
                    x_adv = pgd_attack(model, xb, yb, eps=TRAIN_EPS, alpha=TRAIN_PGD_ALPHA, steps=TRAIN_PGD_STEPS)
                    model.train()
                    optimizer.zero_grad()
                    l_clean = F.cross_entropy(model(xb, n_traj=1), yb)
                    l_adv = F.cross_entropy(model(x_adv, n_traj=1), yb)
                    loss = (1.0 - GAMMA) * l_clean + GAMMA * l_adv
                else:
                    model.train()
                    optimizer.zero_grad()
                    loss = F.cross_entropy(model(xb, n_traj=1), yb)
                loss.backward()
                optimizer.step()
                running += float(loss.item()) * len(xb)

            tr_loss = running / len(x_tr)
            cl = eval_clean(model, x_te, y_te)
            print(
                f"Ep {ep:02d}/{EPOCHS:02d} | loss: {tr_loss:.4f} | clean: {cl['acc']:.2f}% | "
                f"AUC: {cl['auc']:.4f} | {time.perf_counter() - ep_t0:.1f}s"
            )
            history.append({"epoch": ep, "train_loss": tr_loss, "clean_acc": cl["acc"]})

        train_sec = time.perf_counter() - t0
        ckpt_path = Path(f"checkpoints/{name.lower().replace('-', '_')}.pt")
        torch.save(
            {"model_state_dict": base.state_dict(), "depolarizing_p": p_dep, "adv_train": use_adv},
            ckpt_path,
        )

        eval_t0 = time.perf_counter()
        final_clean = eval_clean(model, x_te, y_te)
        attacks: dict = {"fgsm": {}, "pgd": {}, "eot_pgd": {}, "spsa": {}}
        for eps in EVAL_EPS_LIST:
            attacks["fgsm"][str(eps)] = eval_attack(model, x_te, y_te, "fgsm", eps)
            attacks["pgd"][str(eps)] = eval_attack(model, x_te, y_te, "pgd", eps)
            attacks["eot_pgd"][str(eps)] = eval_attack(model, x_sub, y_sub, "eot_pgd", eps, bs=64)
            attacks["spsa"][str(eps)] = eval_attack(model, x_sub, y_sub, "spsa", eps, bs=64)
        eval_sec = time.perf_counter() - eval_t0

        print(
            f"--> [{name}] Clean (2115): {final_clean['acc']:.2f}% (AUC {final_clean['auc']:.4f}, F1 {final_clean['f1']:.4f})\n"
            f"--> [{name}] FGSM    (2115): " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in attacks["fgsm"].items()) + "\n"
            f"--> [{name}] PGD-10  (2115): " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in attacks["pgd"].items()) + "\n"
            f"--> [{name}] EOT-PGD ( 500): " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in attacks["eot_pgd"].items()) + "\n"
            f"--> [{name}] SPSA    ( 500): " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in attacks["spsa"].items()) + "\n"
            f"--> [{name}] Train: {train_sec:.1f}s | Eval: {eval_sec:.1f}s"
        )

        results[name] = {
            "desc": desc,
            "depolarizing_p": p_dep,
            "adv_train": use_adv,
            "eval_traj": eval_traj,
            "history": history,
            "clean": final_clean,
            "attacks": attacks,
            "train_seconds": train_sec,
            "eval_seconds": eval_sec,
            "checkpoint": str(ckpt_path),
        }

    p2_path = Path("../paper2/outputs/results.json")
    p2_results = json.loads(p2_path.read_text())["results"] if p2_path.exists() else None
    save_plots(results, p2_results, out_dir)

    report = {
        "config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "depolarizing_p": DEP_P,
            "gamma": GAMMA,
            "train_eps": TRAIN_EPS,
            "train_pgd_steps": TRAIN_PGD_STEPS,
            "eval_eps_list": EVAL_EPS_LIST,
            "eval_pgd_steps": EVAL_PGD_STEPS,
            "eot_samples": EOT_SAMPLES,
            "spsa_steps": SPSA_STEPS,
            "spsa_samples": SPSA_SAMPLES,
            "n_adaptive_eval": N_ADAPTIVE_EVAL,
            "noisy_eval_traj": NOISY_EVAL_TRAJ,
            "seed": SEED,
        },
        "results": results,
    }
    (out_dir / "results.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved Paper 1 4-method ablation results & plots to {out_dir}/")


if __name__ == "__main__":
    main()
