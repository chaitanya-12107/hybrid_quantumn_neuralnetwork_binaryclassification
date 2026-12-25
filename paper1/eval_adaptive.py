"""Adaptive attack evaluation (PGD-10, EOT-PGD, SPSA) for Paper 1 (hqnn_paper_naft).

Uses the exact same [0, 1] pixel-space settings and balanced 500-image subset as
Paper 2 (/Users/chaitanya/noise_layers) for a strictly apples-to-apples comparison:
  - eps in {0.08, 0.20, 0.30}
  - PGD-10  (random start, alpha = eps/4, 10 steps) on all 2,115 test images
  - EOT-PGD (random start, alpha = eps/4, 10 steps, 6 EOT draws) on 500 balanced test images
  - SPSA    (20 steps, 16 Rademacher samples, delta = 0.05) on 500 balanced test images
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import load_mnist01_pca
from src.model import PaperHQNN

EVAL_EPS_LIST = [0.08, 0.20, 0.30]
PGD_STEPS = 10
EOT_SAMPLES = 6
SPSA_STEPS = 20
SPSA_SAMPLES = 16
N_SUB = 500
STAGE2_EVAL_TRAJ = 5


class PixelWrapper(nn.Module):
    """Differentiable [0, 1] pixel -> PCA(64) -> PaperHQNN wrapper."""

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


def balanced_subset_indices(y: torch.Tensor, n: int, seed: int = 123) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    yn = y.numpy()
    i0 = rng.choice(np.where(yn == 0)[0], size=n // 2, replace=False)
    i1 = rng.choice(np.where(yn == 1)[0], size=n - n // 2, replace=False)
    idx = np.concatenate([i0, i1])
    rng.shuffle(idx)
    return torch.from_numpy(idx)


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


def run_eval(model: PixelWrapper, x: torch.Tensor, y: torch.Tensor, attack: str, eps: float, bs: int = 128) -> float:
    model.eval()
    ok = 0
    alpha = eps / 4.0
    for i in range(0, len(x), bs):
        xb, yb = x[i : i + bs], y[i : i + bs]
        if attack == "pgd10":
            xa = pgd_attack(model, xb, yb, eps=eps, alpha=alpha, steps=PGD_STEPS)
        elif attack == "eot_pgd":
            xa = eot_pgd_attack(model, xb, yb, eps=eps, alpha=alpha, steps=PGD_STEPS, eot_samples=EOT_SAMPLES)
        elif attack == "spsa":
            xa = spsa_attack(model, xb, yb, eps=eps, steps=SPSA_STEPS, samples=SPSA_SAMPLES, delta=0.05)
        else:
            raise ValueError(attack)
        with torch.no_grad():
            ok += int(model(xa).argmax(dim=-1).eq(yb).sum().item())
    return (ok / len(x)) * 100.0


def main() -> None:
    torch.manual_seed(42)
    data = load_mnist01_pca("data/mnist", n_components=64)
    x_te = data["x_test_img"].view(-1, 784)
    y_te = data["y_test"]
    pca_mean, pca_comp = data["pca_mean"], data["pca_components"]

    sub_idx = balanced_subset_indices(y_te, N_SUB, seed=123)
    x_sub, y_sub = x_te[sub_idx], y_te[sub_idx]

    specs = [
        ("stage1_ideal", "checkpoints/stage1_ideal.pt", 0.0, 1),
        ("stage2_noise_aware", "checkpoints/stage2_noise_aware.pt", 0.01, STAGE2_EVAL_TRAJ),
    ]

    report: dict = {}
    for key, ckpt_path, p_dep, eval_traj in specs:
        print(f"\n================ {key} (p={p_dep}, eval_traj={eval_traj}) ================")
        base = PaperHQNN(in_features=64, n_qubits=8, n_layers=6, depolarizing_p=p_dep)
        base.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        wrapped = PixelWrapper(base, pca_mean, pca_comp, eval_traj=eval_traj).eval()

        t0 = time.perf_counter()
        out = {"depolarizing_p": p_dep, "eval_traj": eval_traj, "pgd10": {}, "eot_pgd": {}, "spsa": {}}
        for eps in EVAL_EPS_LIST:
            out["pgd10"][str(eps)] = run_eval(wrapped, x_te, y_te, "pgd10", eps, bs=128)
            out["eot_pgd"][str(eps)] = run_eval(wrapped, x_sub, y_sub, "eot_pgd", eps, bs=64)
            out["spsa"][str(eps)] = run_eval(wrapped, x_sub, y_sub, "spsa", eps, bs=64)

        elapsed = time.perf_counter() - t0
        print(f"PGD-10  (2115): " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in out["pgd10"].items()))
        print(f"EOT-PGD ( 500): " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in out["eot_pgd"].items()))
        print(f"SPSA    ( 500): " + " | ".join(f"ε={k}: {v:.2f}%" for k, v in out["spsa"].items()))
        print(f"Elapsed: {elapsed:.1f}s")
        out["eval_seconds"] = elapsed
        report[key] = out

    out_path = Path("outputs/adaptive_attacks.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved adaptive attack results to {out_path}")


if __name__ == "__main__":
    main()
