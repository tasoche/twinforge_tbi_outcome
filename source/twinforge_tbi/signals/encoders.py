from typing import cast

import torch
from torch import nn


class MaskedLinearBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features + 1, out_features),
            nn.LayerNorm(out_features),
            nn.GELU(),
            nn.Linear(out_features, out_features),
            nn.GELU(),
        )

    def forward(self, values: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        rate = missing.mean(dim=-1, keepdim=True)
        joined = torch.cat([values * (1.0 - rate), rate], dim=-1)
        return cast(torch.Tensor, self.net(joined))


class TemporalGapEncoder(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.value = nn.GRU(in_features + 1, out_features, batch_first=True)
        self.norm = nn.LayerNorm(out_features)

    def forward(self, values: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        joined = torch.cat([values, torch.log1p(delta)], dim=-1)
        encoded, _ = self.value(joined)
        return cast(torch.Tensor, self.norm(encoded))


class TextEmbeddingAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_features), nn.LayerNorm(out_features), nn.GELU()
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.proj(values))


class WaveformSummaryEncoder(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.LayerNorm(out_features),
            nn.SiLU(),
            nn.Linear(out_features, out_features),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.proj(values))


class MultimodalFusion(nn.Module):
    def __init__(
        self,
        tabular_dim: int,
        temporal_dim: int,
        text_dim: int,
        waveform_dim: int,
        hidden_dim: int,
        fusion_dim: int,
    ) -> None:
        super().__init__()
        branch = hidden_dim // 2
        self.tabular = MaskedLinearBlock(tabular_dim, branch)
        self.temporal = TemporalGapEncoder(temporal_dim, branch)
        self.text = TextEmbeddingAdapter(text_dim, branch)
        self.waveform = WaveformSummaryEncoder(waveform_dim, branch)
        self.reliability = nn.Sequential(nn.Linear(4, branch), nn.Sigmoid())
        self.out = nn.Sequential(
            nn.Linear(branch * 4, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, fusion_dim),
        )

    def forward(
        self,
        tabular: torch.Tensor,
        temporal: torch.Tensor,
        text: torch.Tensor,
        waveform: torch.Tensor,
        delta: torch.Tensor,
        missing: torch.Tensor,
    ) -> torch.Tensor:
        rel = self.reliability(missing)
        tab = self.tabular(tabular, missing[..., 0:1]) * rel
        tmp = self.temporal(temporal, delta) * rel
        txt = self.text(text) * rel
        wav = self.waveform(waveform) * rel
        return cast(torch.Tensor, self.out(torch.cat([tab, tmp, txt, wav], dim=-1)))
