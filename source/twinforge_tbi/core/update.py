from typing import cast

import torch
from torch import nn


class UncertaintyCalibrator(nn.Module):
    def __init__(self, state_dim: int, fusion_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + fusion_dim + 1, state_dim),
            nn.GELU(),
            nn.Linear(state_dim, 1),
            nn.Softplus(),
        )

    def forward(
        self, state: torch.Tensor, fused: torch.Tensor, missing_rate: torch.Tensor
    ) -> torch.Tensor:
        return cast(torch.Tensor, self.net(torch.cat([state, fused, missing_rate], dim=-1))).squeeze(
            -1
        )


class GatedStateUpdate(nn.Module):
    def __init__(
        self, state_dim: int, fusion_dim: int, carry_decay: float, temperature: float
    ) -> None:
        super().__init__()
        self.carry_decay = carry_decay
        self.temperature = temperature
        self.update = nn.GRUCell(fusion_dim, state_dim)
        self.calibrator = UncertaintyCalibrator(state_dim, fusion_dim)

    def gate(self, uncertainty: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.temperature * uncertainty).clamp(0.0, 1.0)

    def forward(
        self, previous: torch.Tensor, fused: torch.Tensor, missing_rate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        uncertainty = self.calibrator(previous, fused, missing_rate)
        candidate = self.update(fused, previous)
        carried = self.carry_decay * previous
        gate = self.gate(uncertainty).unsqueeze(-1)
        state = (1.0 - gate) * carried + gate * candidate
        return state, uncertainty, gate.squeeze(-1)
