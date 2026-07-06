import torch
from torch import nn


class TaskHeads(nn.Module):
    def __init__(self, state_dim: int) -> None:
        super().__init__()
        self.mortality = nn.Linear(state_dim, 1)
        self.los = nn.Sequential(
            nn.Linear(state_dim, state_dim // 2),
            nn.GELU(),
            nn.Linear(state_dim // 2, 1),
            nn.Softplus(),
        )
        self.deterioration = nn.Linear(state_dim, 1)
        self.icp = nn.Linear(state_dim, 1)
        self.gose = nn.Linear(state_dim, 1)

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "mortality": self.mortality(state).squeeze(-1),
            "los": self.los(state).squeeze(-1),
            "deterioration": self.deterioration(state).squeeze(-1),
            "icp": self.icp(state).squeeze(-1),
            "gose": self.gose(state).squeeze(-1),
        }
