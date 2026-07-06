from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class BinaryScores:
    auroc: float
    auprc: float
    brier: float
    ece: float
    calibration_slope: float


def expected_calibration_error(prob: torch.Tensor, target: torch.Tensor, bins: int = 15) -> float:
    p = prob.detach().cpu().float()
    y = target.detach().cpu().float()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    total = torch.tensor(0.0)
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1])
        if mask.any():
            total = total + mask.float().mean() * torch.abs(p[mask].mean() - y[mask].mean())
    return float(total.item())


def calibration_slope(prob: torch.Tensor, target: torch.Tensor) -> float:
    p = prob.detach().cpu().numpy().clip(1e-5, 1.0 - 1e-5)
    y = target.detach().cpu().numpy()
    logit = np.log(p / (1.0 - p))
    if np.std(logit) == 0.0:
        return 0.0
    return float(np.polyfit(logit, y, 1)[0])


def binary_scores(logits: torch.Tensor, target: torch.Tensor) -> BinaryScores:
    prob = torch.sigmoid(logits).detach().cpu()
    y = target.detach().cpu()
    varied = torch.unique(y).numel() > 1
    auroc = float(roc_auc_score(y.numpy(), prob.numpy())) if varied else 0.5
    auprc = (
        float(average_precision_score(y.numpy(), prob.numpy()))
        if varied
        else float(y.mean().item())
    )
    brier = float(brier_score_loss(y.numpy(), prob.numpy()))
    ece = expected_calibration_error(prob, y)
    slope = calibration_slope(prob, y)
    return BinaryScores(auroc, auprc, brier, ece, slope)


def coverage(prediction_sets: list[set[int]], target: torch.Tensor) -> float:
    hits = [
        int(int(label.item()) in item) for item, label in zip(prediction_sets, target, strict=True)
    ]
    return float(np.mean(hits)) if hits else 0.0


def mean_absolute_error(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(prediction.detach().cpu() - target.detach().cpu())).item())
