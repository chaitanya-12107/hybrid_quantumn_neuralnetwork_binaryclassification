"""Paper implementation: two-stage noise-aware fine-tuning (PCA-64 + 8q/6L circular-CNOT PQC).

Evaluates:
  1. Stage 1 HQNN (ideal noiseless statevector, 12 epochs, lr=1e-3, B=64)
  2. Stage 2 HQNN (noise-aware fine-tuning: 4 epochs, lr=5e-4, depolarizing p=0.01,
     30% FGSM eps=0.04 adversarial augmentation per batch)
  3. Classical MLP baseline (same 64->128->64->8 encoder + 16-unit hidden layer)
  4. Small Classical MLP baseline (Table IX style: PCA(8) -> 16 -> 2)

Metrics on FULL official 2,115 MNIST 0/1 test set:
  - Clean Accuracy, ROC-AUC, Precision, Recall, F1, Confusion Matrix
  - PCA-space FGSM (eps = 0.00, 0.02, 0.04, 0.06, 0.08) and PGD-7 (eps = 0.08, alpha = 0.02)
  - Pixel-space [0, 1] FGSM (eps = 0.02, 0.04, 0.06, 0.08, 0.20) and PGD-7 (eps = 0.08, 0.20)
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
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_mnist01_pca
from src.model import PaperClassicalMLP, PaperHQNN, SmallClassicalMLP


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_clean(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 128, n_traj: int = 1) -> dict:
    model.eval()
    probs_all = []
    preds_all = []
    loss_sum = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i : i + batch_size]
            yb = y[i : i + batch_size]
            logits = model(xb, n_trajectories=n_traj)
            loss_sum += float(loss_fn(logits, yb).item())
            p = F.softmax(logits, dim=-1)
            probs_all.append(p[:, 1].cpu().numpy())
            preds_all.append(p.argmax(dim=-1).cpu().numpy())
    probs1 = np.concatenate(probs_all)
    preds = np.concatenate(preds_all)
    yt = y.cpu().numpy()
    acc = float((preds == yt).mean()) * 100.0
    return {
        "acc": acc,
        "loss": loss_sum / len(x),
        "auc": float(roc_auc_score(yt, probs1)),
        "precision": float(precision_score(yt, preds, zero_division=0)),
        "recall": float(recall_score(yt, preds, zero_division=0)),
        "f1": float(f1_score(yt, preds, zero_division=0)),
        "cm": confusion_matrix(yt, preds).tolist(),
    }


def fgsm_pca(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float, clip_bounds: tuple[float, float] | None = None, n_traj: int = 1) -> torch.Tensor:
    xa = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(xa, n_trajectories=n_traj), y)
    grad = torch.autograd.grad(loss, xa)[0]
    adv = xa.detach() + eps * grad.sign()
    if clip_bounds is not None:
        adv = adv.clamp(clip_bounds[0], clip_bounds[1])
    return adv


def pgd_pca(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float, alpha: float, steps: int = 7, clip_bounds: tuple[float, float] | None = None, n_traj: int = 1) -> torch.Tensor:
    xa = x.detach().clone()
    for _ in range(steps):
        xa.requires_grad_(True)
        loss = F.cross_entropy(model(xa, n_trajectories=n_traj), y)
        grad = torch.autograd.grad(loss, xa)[0]
        with torch.no_grad():
            xa = xa + alpha * grad.sign()
            xa = x + (xa - x).clamp(-eps, eps)
            if clip_bounds is not None:
                xa = xa.clamp(clip_bounds[0], clip_bounds[1])
    return xa.detach()


def eval_pca_attacks(model: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor, eps_list: list[float], clip_bounds: tuple[float, float] | None = None, batch_size: int = 128, n_traj: int = 1) -> dict:
    model.eval()
    out = {"fgsm": {}, "pgd7": {}}
    for eps in eps_list:
        ok = 0
        for i in range(0, len(x_test), batch_size):
            xb, yb = x_test[i : i + batch_size], y_test[i : i + batch_size]
            xa = xb if eps == 0.0 else fgsm_pca(model, xb, yb, eps, clip_bounds=clip_bounds, n_traj=n_traj)
            with torch.no_grad():
                ok += int(model(xa, n_trajectories=n_traj).argmax(dim=-1).eq(yb).sum().item())
        out["fgsm"][str(eps)] = ok / len(x_test) * 100.0

    # PGD-7 at eps=0.08, alpha=0.02 (and also eps=0.08, alpha=0.01)
    for label, eps, alpha in [("eps0.08_a0.02", 0.08, 0.02), ("eps0.08_a0.01", 0.08, 0.01)]:
        ok = 0
        for i in range(0, len(x_test), batch_size):
            xb, yb = x_test[i : i + batch_size], y_test[i : i + batch_size]
            xa = pgd_pca(model, xb, yb, eps=eps, alpha=alpha, steps=7, clip_bounds=clip_bounds, n_traj=n_traj)
            with torch.no_grad():
                ok += int(model(xa, n_trajectories=n_traj).argmax(dim=-1).eq(yb).sum().item())
        out["pgd7"][label] = ok / len(x_test) * 100.0
    return out


class PixelToPCAModel(nn.Module):
    """Wraps a PCA-space model so pixel-space [0, 1] attacks differentiate end-to-end."""

    def __init__(self, base: nn.Module, pca_mean: torch.Tensor, pca_components: torch.Tensor) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("pca_mean", pca_mean)
        self.register_buffer("pca_components", pca_components)  # (k, 784)

    def forward(self, x_img: torch.Tensor, n_trajectories: int = 1) -> torch.Tensor:
        flat = x_img.view(x_img.size(0), -1)
        x_pca = torch.matmul(flat - self.pca_mean, self.pca_components.T)
        return self.base(x_pca, n_trajectories=n_trajectories)


def eval_pixel_attacks(base_model: nn.Module, x_img: torch.Tensor, y: torch.Tensor, pca_mean: torch.Tensor, pca_comp: torch.Tensor, n_traj: int = 1, batch_size: int = 128) -> dict:
    wrapped = PixelToPCAModel(base_model, pca_mean, pca_comp).eval()
    out = {"fgsm": {}, "pgd7": {}}
    for eps in [0.02, 0.04, 0.06, 0.08, 0.20, 0.30]:
        ok = 0
        for i in range(0, len(x_img), batch_size):
            xb, yb = x_img[i : i + batch_size], y[i : i + batch_size]
            xa = fgsm_pca(wrapped, xb, yb, eps=eps, clip_bounds=(0.0, 1.0), n_traj=n_traj)
            with torch.no_grad():
                ok += int(wrapped(xa, n_trajectories=n_traj).argmax(dim=-1).eq(yb).sum().item())
        out["fgsm"][str(eps)] = ok / len(x_img) * 100.0

    for eps, alpha in [(0.08, 0.02), (0.20, 0.04), (0.30, 0.06)]:
        ok = 0
        for i in range(0, len(x_img), batch_size):
            xb, yb = x_img[i : i + batch_size], y[i : i + batch_size]
            xa = pgd_pca(wrapped, xb, yb, eps=eps, alpha=alpha, steps=7, clip_bounds=(0.0, 1.0), n_traj=n_traj)
            with torch.no_grad():
                ok += int(wrapped(xa, n_trajectories=n_traj).argmax(dim=-1).eq(yb).sum().item())
        out["pgd7"][f"eps{eps}"] = ok / len(x_img) * 100.0
    return out


def save_plots(results: dict, stage1_hist: list[dict], stage2_hist: list[dict], out_dir: Path) -> None:
    # 1) Training curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    all_hist = stage1_hist + stage2_hist
    ep = range(1, len(all_hist) + 1)
    axes[0].plot(ep, [h["train_loss"] for h in all_hist], marker="o", label="Train loss")
    axes[0].plot(ep, [h["test_loss"] for h in all_hist], marker="s", label="Test loss")
    axes[0].axvline(len(stage1_hist) + 0.5, color="gray", linestyle="--", label="Stage 2 (p=0.01)")
    axes[0].set_title("Two-Stage Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, [h["test_acc"] for h in all_hist], marker="s", color="green", label="Test acc (%)")
    axes[1].axvline(len(stage1_hist) + 0.5, color="gray", linestyle="--", label="Stage 2 (p=0.01)")
    axes[1].set_title("Test Accuracy Across Stages")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2) Robustness curves (Pixel-space FGSM — where attacks actually move accuracy!)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    names = [
        ("stage1_ideal", "HQNN Stage 1 (ideal)"),
        ("stage2_noise_aware", "HQNN Stage 2 (p=0.01 + FGSM FT)"),
        ("classical_matched_mlp", "Classical MLP (64→128→64→8→16→2)"),
        ("classical_small_mlp", "Classical Small MLP (PCA8→16→2)"),
    ]
    px_eps = [0.02, 0.04, 0.06, 0.08, 0.20, 0.30]
    for key, label in names:
        ys = [results[key]["clean"]["acc"]] + [results[key]["pixel_attacks"]["fgsm"][str(e)] for e in px_eps]
        axes[0].plot([0.0] + px_eps, ys, marker="o", label=label)
    axes[0].set_title("Pixel-Space [0,1] FGSM Robustness (2,115 test)")
    axes[0].set_xlabel("ε (L∞ in [0, 1] pixel space)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Bar chart: Pixel-space PGD-7
    labels_short = ["Stage 1\n(ideal)", "Stage 2\n(noise-aware)", "Classical\n(matched)", "Classical\n(small)"]
    x = np.arange(len(names))
    w = 0.25
    for idx, eps in enumerate([0.08, 0.20, 0.30]):
        vals = [results[k]["pixel_attacks"]["pgd7"][f"eps{eps}"] for k, _ in names]
        axes[1].bar(x + (idx - 1) * w, vals, w, label=f"PGD-7 ε={eps}")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels_short, fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Pixel-Space [0,1] PGD-7 Robustness")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "robustness_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)

    data = load_mnist01_pca("data/mnist", n_components=64)
    x_tr, y_tr = data["x_train_pca"], data["y_train"]
    x_te, y_te = data["x_test_pca"], data["y_test"]
    x_te_img = data["x_test_img"]
    pca_mean, pca_comp = data["pca_mean"], data["pca_components"]

    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()

    # ================================================================
    # STAGE 1: Ideal noiseless training (12 epochs, lr=1e-3, B=64)
    # ================================================================
    print("\n================ STAGE 1: Ideal HQNN (8q/6L, p=0.0) ================")
    hqnn = PaperHQNN(in_features=64, n_qubits=8, n_layers=6, depolarizing_p=0.0)
    n_qparams = sum(p.numel() for p in hqnn.quantum.parameters())
    n_tparams = sum(p.numel() for p in hqnn.parameters())
    print(f"Quantum params: {n_qparams} | Total params: {n_tparams:,}")

    opt1 = torch.optim.Adam(hqnn.parameters(), lr=1e-3, weight_decay=1e-4)
    stage1_hist = []
    t0 = time.perf_counter()
    for ep in range(1, 13):
        hqnn.train()
        running = 0.0
        for xb, yb in train_loader:
            opt1.zero_grad()
            loss = loss_fn(hqnn(xb), yb)
            loss.backward()
            opt1.step()
            running += float(loss.item()) * len(xb)
        tr_loss = running / len(x_tr)
        metrics = evaluate_clean(hqnn, x_te, y_te)
        stage1_hist.append({"epoch": ep, "train_loss": tr_loss, "test_loss": metrics["loss"], "test_acc": metrics["acc"]})
        print(f"S1 Ep {ep:02d}/12 | train loss: {tr_loss:.4f} | test acc: {metrics['acc']:.2f}% | AUC: {metrics['auc']:.4f} | test loss: {metrics['loss']:.4f}")
    s1_sec = time.perf_counter() - t0
    torch.save(hqnn.state_dict(), "checkpoints/stage1_ideal.pt")
    print(f"Stage 1 time: {s1_sec:.1f}s")

    s1_clean = evaluate_clean(hqnn, x_te, y_te)
    s1_pca_atk = eval_pca_attacks(hqnn, x_te, y_te, eps_list=[0.0, 0.02, 0.04, 0.06, 0.08], clip_bounds=None)
    s1_pix_atk = eval_pixel_attacks(hqnn, x_te_img, y_te, pca_mean, pca_comp)

    # ================================================================
    # STAGE 2: Noise-aware fine-tuning (4 epochs, lr=5e-4, p=0.01,
    #          30% FGSM eps=0.04 adversarial examples per batch)
    # ================================================================
    print("\n================ STAGE 2: Noise-Aware Fine-Tuning (p=0.01) ================")
    hqnn_ft = PaperHQNN(in_features=64, n_qubits=8, n_layers=6, depolarizing_p=0.01)
    hqnn_ft.load_state_dict(torch.load("checkpoints/stage1_ideal.pt", weights_only=True))
    opt2 = torch.optim.Adam(hqnn_ft.parameters(), lr=5e-4, weight_decay=1e-4)
    stage2_hist = []
    t0 = time.perf_counter()
    for ep in range(1, 5):
        hqnn_ft.train()
        running = 0.0
        for xb, yb in train_loader:
            n_adv = max(1, int(0.30 * len(xb)))
            hqnn_ft.eval()
            x_adv = fgsm_pca(hqnn_ft, xb[:n_adv], yb[:n_adv], eps=0.04, n_traj=1)
            xb_mix = torch.cat([x_adv, xb[n_adv:]], dim=0)
            hqnn_ft.train()
            opt2.zero_grad()
            loss = loss_fn(hqnn_ft(xb_mix, n_trajectories=1), yb)
            loss.backward()
            opt2.step()
            running += float(loss.item()) * len(xb)
        tr_loss = running / len(x_tr)
        metrics = evaluate_clean(hqnn_ft, x_te, y_te, n_traj=3)
        stage2_hist.append({"epoch": ep, "train_loss": tr_loss, "test_loss": metrics["loss"], "test_acc": metrics["acc"]})
        print(f"S2 Ep {ep:02d}/04 | train loss: {tr_loss:.4f} | test acc: {metrics['acc']:.2f}% | AUC: {metrics['auc']:.4f} | test loss: {metrics['loss']:.4f}")
    s2_sec = time.perf_counter() - t0
    torch.save(hqnn_ft.state_dict(), "checkpoints/stage2_noise_aware.pt")
    print(f"Stage 2 time: {s2_sec:.1f}s")

    # Evaluate Stage 2 using 5 quantum trajectories (low-variance unbiased mixed-state mean)
    s2_clean = evaluate_clean(hqnn_ft, x_te, y_te, n_traj=5)
    s2_pca_atk = eval_pca_attacks(hqnn_ft, x_te, y_te, eps_list=[0.0, 0.02, 0.04, 0.06, 0.08], clip_bounds=None, n_traj=3)
    s2_pix_atk = eval_pixel_attacks(hqnn_ft, x_te_img, y_te, pca_mean, pca_comp, n_traj=3)

    # ================================================================
    # CLASSICAL BASELINE 1: Matched encoder (64->128->64->8->16->2)
    # ================================================================
    print("\n================ Classical MLP (matched encoder) ================")
    set_seed(42)
    mlp_m = PaperClassicalMLP(in_features=64)
    opt_m = torch.optim.Adam(mlp_m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(1, 13):
        mlp_m.train()
        for xb, yb in train_loader:
            opt_m.zero_grad()
            loss_fn(mlp_m(xb), yb).backward()
            opt_m.step()
    cm_clean = evaluate_clean(mlp_m, x_te, y_te)
    cm_pca_atk = eval_pca_attacks(mlp_m, x_te, y_te, eps_list=[0.0, 0.02, 0.04, 0.06, 0.08])
    cm_pix_atk = eval_pixel_attacks(mlp_m, x_te_img, y_te, pca_mean, pca_comp)
    print(f"Matched MLP clean: {cm_clean['acc']:.2f}% | AUC: {cm_clean['auc']:.4f} | params: {sum(p.numel() for p in mlp_m.parameters()):,}")

    # ================================================================
    # CLASSICAL BASELINE 2: Small Table IX MLP (PCA(8)->16->2)
    # ================================================================
    print("\n================ Classical Small MLP (PCA8->16->2) ================")
    set_seed(42)
    mlp_s = SmallClassicalMLP(in_features=8)
    s_loader = DataLoader(TensorDataset(x_tr[:, :8], y_tr), batch_size=64, shuffle=True)
    opt_s = torch.optim.Adam(mlp_s.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(1, 13):
        mlp_s.train()
        for xb, yb in s_loader:
            opt_s.zero_grad()
            loss_fn(mlp_s(xb), yb).backward()
            opt_s.step()
    cs_clean = evaluate_clean(mlp_s, x_te[:, :8], y_te)
    cs_pca_atk = eval_pca_attacks(mlp_s, x_te[:, :8], y_te, eps_list=[0.0, 0.02, 0.04, 0.06, 0.08])
    cs_pix_atk = eval_pixel_attacks(mlp_s, x_te_img, y_te, pca_mean, pca_comp[:8])
    print(f"Small MLP clean: {cs_clean['acc']:.2f}% | AUC: {cs_clean['auc']:.4f} | params: {sum(p.numel() for p in mlp_s.parameters()):,}")

    results = {
        "stage1_ideal": {
            "params_total": n_tparams, "params_quantum": n_qparams, "train_seconds": s1_sec,
            "clean": s1_clean, "pca_attacks": s1_pca_atk, "pixel_attacks": s1_pix_atk,
        },
        "stage2_noise_aware": {
            "params_total": n_tparams, "params_quantum": n_qparams, "train_seconds": s2_sec,
            "clean": s2_clean, "pca_attacks": s2_pca_atk, "pixel_attacks": s2_pix_atk,
        },
        "classical_matched_mlp": {
            "params_total": sum(p.numel() for p in mlp_m.parameters()),
            "clean": cm_clean, "pca_attacks": cm_pca_atk, "pixel_attacks": cm_pix_atk,
        },
        "classical_small_mlp": {
            "params_total": sum(p.numel() for p in mlp_s.parameters()),
            "clean": cs_clean, "pca_attacks": cs_pca_atk, "pixel_attacks": cs_pix_atk,
        },
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    save_plots(results, stage1_hist, stage2_hist, out_dir)

    print("\n================ SUMMARY (2,115 official MNIST 0/1 test images) ================")
    for key in ["stage1_ideal", "stage2_noise_aware", "classical_matched_mlp", "classical_small_mlp"]:
        r = results[key]
        print(
            f"\n[{key}] Clean: {r['clean']['acc']:.2f}% | AUC: {r['clean']['auc']:.4f} | F1: {r['clean']['f1']:.4f}\n"
            f"  PCA FGSM   : " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in r["pca_attacks"]["fgsm"].items()) + "\n"
            f"  PCA PGD-7  : " + " | ".join(f"{k}: {v:.2f}%" for k, v in r["pca_attacks"]["pgd7"].items()) + "\n"
            f"  Pixel FGSM : " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in r["pixel_attacks"]["fgsm"].items()) + "\n"
            f"  Pixel PGD-7: " + " | ".join(f"{k}: {v:.2f}%" for k, v in r["pixel_attacks"]["pgd7"].items())
        )
    print(f"\nSaved outputs to {out_dir}/")


if __name__ == "__main__":
    main()
