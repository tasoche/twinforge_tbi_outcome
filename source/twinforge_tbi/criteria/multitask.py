from dataclasses import dataclass

import torch
from torch import nn

from twinforge_tbi.common.types import StreamOutput, TargetBatch


@dataclass(frozen=True)
class LossWeights:
    mortality: float
    los: float
    deterioration: float
    icp: float
    gose: float


class MaskedMultitaskLoss(nn.Module):
    def __init__(self, weights: LossWeights) -> None:
        super().__init__()
        self.weights = weights
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.reg = nn.SmoothL1Loss(reduction="none")

    def masked_mean(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum().clamp_min(1.0)
        return (values * mask).sum() / denom

    def forward(
        self, output: StreamOutput, target: TargetBatch
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        last = -1
        mortality = self.masked_mean(
            self.bce(output.mortality[:, last], target.mortality), target.mortality_mask
        )
        los = self.masked_mean(self.reg(output.los[:, last], target.los), target.los_mask)
        deterioration = self.masked_mean(
            self.bce(output.deterioration[:, last], target.deterioration), target.deterioration_mask
        )
        icp = self.masked_mean(self.bce(output.icp[:, last], target.icp), target.icp_mask)
        gose = self.masked_mean(self.bce(output.gose[:, last], target.gose), target.gose_mask)
        total = (
            mortality * self.weights.mortality
            + los * self.weights.los
            + deterioration * self.weights.deterioration
            + icp * self.weights.icp
            + gose * self.weights.gose
        )
        return total, {
            "mortality": mortality,
            "los": los,
            "deterioration": deterioration,
            "icp": icp,
            "gose": gose,
        }
