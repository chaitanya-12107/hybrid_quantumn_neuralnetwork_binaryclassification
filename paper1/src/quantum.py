"""8-qubit, 6-layer PQC with data re-uploading, circular CNOTs, and depolarizing noise.

Matches Section III-E & III-F of the attached paper:
  - Starts in |0>^{\otimes 8}
  - For each layer l in 1..6:
      1. Data encoding (re-uploaded): U_enc(z) = \otimes_i RY(z_i)
      2. Circular CNOT entanglement:  CNOT(i, (i + 1) mod 8)
      3. Variational rotations:       RX(theta_{l,i,0}) * RY(theta_{l,i,1}) * RZ(theta_{l,i,2})
         (6 * 8 * 3 = 144 trainable quantum parameters)
      4. Optional depolarizing channel per qubit after each variational layer:
         E_dep(rho) = (1 - p) * rho + (p / 3) * (X rho X + Y rho Y + Z rho Z)
  - Measures Pauli-Z expectation <Z_i> in [-1, 1] on all 8 qubits.

Noise simulation uses unbiased Pauli-Kraus quantum trajectories (Eq. 44 in the paper):
each qubit independently undergoes I (1-p), X (p/3), Y (p/3), or Z (p/3).
Averaging over trajectories exactly reproduces the mixed-state density-matrix expectation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

N_QUBITS = 8
N_LAYERS = 6


def _build_z_signs(n_qubits: int) -> torch.Tensor:
    dim = 1 << n_qubits
    basis = torch.arange(dim, dtype=torch.long)
    return torch.stack(
        [torch.where(((basis >> q) & 1) == 0, 1.0, -1.0) for q in range(n_qubits)],
        dim=0,
    )


def _build_cnot_ring_perm(n_qubits: int) -> torch.Tensor:
    """Precompute little-endian basis permutation for CNOT(0,1), ..., CNOT(n-1,0)."""
    dim = 1 << n_qubits
    perm = list(range(dim))
    for q in range(n_qubits):
        ctrl = q
        tgt = (q + 1) % n_qubits
        new_perm = [0] * dim
        for new_idx in range(dim):
            src_idx = new_idx ^ (1 << tgt) if ((new_idx >> ctrl) & 1) else new_idx
            new_perm[new_idx] = perm[src_idx]
        perm = new_perm
    return torch.tensor(perm, dtype=torch.long)


def _apply_rx(state: torch.Tensor, angles: torch.Tensor, qubit: int, dim: int) -> torch.Tensor:
    batch_size = state.shape[0]
    half = angles * 0.5
    c = torch.cos(half).to(state.dtype).view(batch_size, 1, 1)
    s = (-1j * torch.sin(half)).to(state.dtype).view(batch_size, 1, 1)
    low = 1 << qubit
    high = dim >> (qubit + 1)
    view = state.reshape(batch_size, high, 2, low)
    a0, a1 = view[:, :, 0, :], view[:, :, 1, :]
    out0 = c * a0 + s * a1
    out1 = s * a0 + c * a1
    return torch.stack((out0, out1), dim=2).reshape(batch_size, dim)


def _apply_ry(state: torch.Tensor, angles: torch.Tensor, qubit: int, dim: int) -> torch.Tensor:
    batch_size = state.shape[0]
    half = angles * 0.5
    c = torch.cos(half).to(state.dtype).view(batch_size, 1, 1)
    s = torch.sin(half).to(state.dtype).view(batch_size, 1, 1)
    low = 1 << qubit
    high = dim >> (qubit + 1)
    view = state.reshape(batch_size, high, 2, low)
    a0, a1 = view[:, :, 0, :], view[:, :, 1, :]
    out0 = c * a0 - s * a1
    out1 = s * a0 + c * a1
    return torch.stack((out0, out1), dim=2).reshape(batch_size, dim)


def _apply_rz(state: torch.Tensor, angle: torch.Tensor, z_sign_q: torch.Tensor) -> torch.Tensor:
    half = angle * 0.5
    p0 = torch.exp(-1j * half.to(torch.float64)).to(state.dtype)
    p1 = torch.exp(1j * half.to(torch.float64)).to(state.dtype)
    phases = torch.where(z_sign_q > 0, p0, p1)
    return state * phases.unsqueeze(0)


def _apply_pauli_depolarizing(state: torch.Tensor, qubit: int, p: float, dim: int) -> torch.Tensor:
    """Apply a single-qubit Pauli-Kraus sample for E_dep(rho) with error rate p."""
    batch_size = state.shape[0]
    # Sample per-item outcome: 0=I (1-p), 1=X (p/3), 2=Y (p/3), 3=Z (p/3)
    u = torch.rand(batch_size, device=state.device)
    t1 = 1.0 - p
    t2 = 1.0 - (2.0 * p / 3.0)
    t3 = 1.0 - (p / 3.0)
    is_x = (u >= t1) & (u < t2)
    is_y = (u >= t2) & (u < t3)
    is_z = u >= t3

    if not (is_x.any() or is_y.any() or is_z.any()):
        return state

    low = 1 << qubit
    high = dim >> (qubit + 1)
    view = state.reshape(batch_size, high, 2, low)
    a0, a1 = view[:, :, 0, :], view[:, :, 1, :]

    mx = is_x.view(batch_size, 1, 1)
    my = is_y.view(batch_size, 1, 1)
    mz = is_z.view(batch_size, 1, 1)

    # X: (a1, a0) | Y: (-i*a1, i*a0) | Z: (a0, -a1) | I: (a0, a1)
    out0 = torch.where(mx, a1, torch.where(my, -1j * a1, a0))
    out1 = torch.where(mx, a0, torch.where(my, 1j * a0, torch.where(mz, -a1, a1)))
    return torch.stack((out0, out1), dim=2).reshape(batch_size, dim)


class PaperPQC(nn.Module):
    """8-qubit, 6-layer data-reuploading circular-CNOT PQC with depolarizing noise."""

    def __init__(
        self,
        n_qubits: int = N_QUBITS,
        n_layers: int = N_LAYERS,
        depolarizing_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dim = 1 << n_qubits
        self.depolarizing_p = float(depolarizing_p)

        # 6 * 8 * 3 = 144 trainable variational parameters (RX, RY, RZ)
        self.theta = nn.Parameter(torch.empty(n_layers, n_qubits, 3).uniform_(-0.2, 0.2))

        self.register_buffer("z_signs", _build_z_signs(n_qubits))
        self.register_buffer("cnot_perm", _build_cnot_ring_perm(n_qubits))

    def _run_once(self, inputs: torch.Tensor, p: float) -> torch.Tensor:
        batch_size = inputs.shape[0]
        # Start in |0>^{\otimes 8}
        state = torch.zeros(batch_size, self.dim, dtype=torch.complex64, device=inputs.device)
        state[:, 0] = 1.0

        for l in range(self.n_layers):
            # 1) Data encoding (re-uploading): RY(z_i) on each qubit
            for q in range(self.n_qubits):
                state = _apply_ry(state, inputs[:, q], q, self.dim)

            # 2) Circular entanglement: CNOT(i, (i+1) mod 8)
            state = state.index_select(dim=1, index=self.cnot_perm)

            # 3) Variational layer: RX, RY, RZ on each qubit
            for q in range(self.n_qubits):
                state = _apply_rx(state, self.theta[l, q, 0].expand(batch_size), q, self.dim)
                state = _apply_ry(state, self.theta[l, q, 1].expand(batch_size), q, self.dim)
                state = _apply_rz(state, self.theta[l, q, 2], self.z_signs[q])

            # 4) Depolarizing noise after each variational layer (if p > 0)
            if p > 0.0:
                for q in range(self.n_qubits):
                    state = _apply_pauli_depolarizing(state, q, p, self.dim)

        probs = state.real ** 2 + state.imag ** 2
        return torch.matmul(probs, self.z_signs.T)

    def forward(self, inputs: torch.Tensor, n_trajectories: int = 1) -> torch.Tensor:
        p = self.depolarizing_p
        if p <= 0.0 or n_trajectories <= 1:
            return self._run_once(inputs, p)

        acc = self._run_once(inputs, p)
        for _ in range(n_trajectories - 1):
            acc = acc + self._run_once(inputs, p)
        return acc / float(n_trajectories)
