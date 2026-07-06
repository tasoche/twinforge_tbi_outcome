from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PartitionKey:
    horizon: int
    stratum: int


class HorizonStratifiedConformal:
    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.thresholds: dict[PartitionKey, float] = {}
        self.default_threshold = 1.0

    def fit(self, scores: torch.Tensor, horizons: torch.Tensor, strata: torch.Tensor) -> None:
        self.thresholds.clear()
        flat_scores = scores.detach().float().reshape(-1)
        flat_h = horizons.detach().reshape(-1)
        flat_r = strata.detach().reshape(-1)
        for h in torch.unique(flat_h).tolist():
            for r in torch.unique(flat_r).tolist():
                mask = (flat_h == h) & (flat_r == r)
                vals = flat_scores[mask]
                if vals.numel() == 0:
                    continue
                rank = min(
                    vals.numel(),
                    max(
                        1,
                        int(
                            torch.ceil(torch.tensor((vals.numel() + 1) * (1.0 - self.alpha))).item()
                        ),
                    ),
                )
                sorted_vals = torch.sort(vals).values
                self.thresholds[PartitionKey(int(h), int(r))] = float(sorted_vals[rank - 1].item())
        if flat_scores.numel() > 0:
            self.default_threshold = float(torch.quantile(flat_scores, 1.0 - self.alpha).item())

    def threshold(self, horizon: int, stratum: int) -> float:
        return self.thresholds.get(PartitionKey(horizon, stratum), self.default_threshold)

    def classification_set(self, probability: float, horizon: int, stratum: int) -> set[int]:
        q = self.threshold(horizon, stratum)
        values = set()
        if 1.0 - probability <= q:
            values.add(1)
        if probability <= q:
            values.add(0)
        return values

    def regression_interval(self, value: float, horizon: int, stratum: int) -> tuple[float, float]:
        q = self.threshold(horizon, stratum)
        return value - q, value + q


def binary_nonconformity(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    return torch.where(labels > 0.5, 1.0 - probs, probs)


def regression_nonconformity(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.abs(prediction - target)
