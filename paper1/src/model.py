"""Models from the attached paper: PaperHQNN and Classical MLP control baselines."""

from __future__ import annotations

import torch
import torch.nn as nn

from .quantum import N_LAYERS, N_QUBITS, PaperPQC


def _xavier_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class PaperHQNN(nn.Module):
    """Exact paper architecture (Section III-D & III-E):
        PCA(64) -> Linear(64,128)->ReLU -> Linear(128,64)->ReLU -> Linear(64,8)
                -> PaperPQC(8 qubits, 6 layers, data re-upload, circular CNOTs, RX/RY/RZ)
                -> Linear(8, 2) logits
    No dropout is used in the classical encoder (per Section III-D).
    """

    def __init__(
        self,
        in_features: int = 64,
        n_qubits: int = N_QUBITS,
        n_layers: int = N_LAYERS,
        depolarizing_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_qubits),
        )
        self.encoder.apply(_xavier_init)
        self.quantum = PaperPQC(n_qubits=n_qubits, n_layers=n_layers, depolarizing_p=depolarizing_p)
        self.readout = nn.Linear(n_qubits, 2)
        _xavier_init(self.readout)

    def forward(self, x_pca: torch.Tensor, n_trajectories: int = 1) -> torch.Tensor:
        z = self.encoder(x_pca)
        z_exp = self.quantum(z, n_trajectories=n_trajectories)
        return self.readout(z_exp)


class PaperClassicalMLP(nn.Module):
    """Classical control with the exact same encoder (64->128->64->8) + hidden(16)->2."""

    def __init__(self, in_features: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 8),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )
        self.net.apply(_xavier_init)

    def forward(self, x_pca: torch.Tensor, n_trajectories: int = 1) -> torch.Tensor:
        return self.net(x_pca)


class SmallClassicalMLP(nn.Module):
    """Exact Table IX MLP head baseline: PCA(8) -> hidden(16, ReLU) -> 2 (210 params)."""

    def __init__(self, in_features: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )
        self.net.apply(_xavier_init)

    def forward(self, x_pca8: torch.Tensor, n_trajectories: int = 1) -> torch.Tensor:
        return self.net(x_pca8)
