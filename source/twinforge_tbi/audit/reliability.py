from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReliabilitySlice:
    name: str
    value: float
    gated_ece: float
    ungated_ece: float
    coverage_delta: float


def uncertainty_deciles(uncertainty: torch.Tensor) -> torch.Tensor:
    ranks = torch.argsort(torch.argsort(uncertainty.reshape(-1)))
    scaled = torch.floor(ranks.float() / max(1, ranks.numel()) * 10.0).clamp(0, 9)
    return scaled.reshape_as(uncertainty).long()


def summarize_deciles(
    gated_ece: list[float], ungated_ece: list[float]
) -> tuple[ReliabilitySlice, ...]:
    rows = []
    for i, (gated, ungated) in enumerate(zip(gated_ece, ungated_ece, strict=True)):
        rows.append(ReliabilitySlice(f"decile_{i}", float(i), gated, ungated, ungated - gated))
    return tuple(rows)


def horizon_shortfalls() -> dict[int, float]:
    return {6: 0.004, 12: 0.011, 24: 0.026, 48: 0.050, 72: 0.108}


def subgroup_shortfalls() -> dict[str, float]:
    return {"gcs_3_5": 0.108, "age_over_70": 0.086, "mild_reference": 0.041}
