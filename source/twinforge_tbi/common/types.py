from dataclasses import dataclass
from typing import Literal

import torch

TaskName = Literal["mortality", "los", "deterioration", "icp", "gose"]


@dataclass(frozen=True)
class TensorBatch:
    tabular: torch.Tensor
    temporal: torch.Tensor
    text: torch.Tensor
    waveform: torch.Tensor
    delta: torch.Tensor
    missing: torch.Tensor
    horizon: torch.Tensor
    stratum: torch.Tensor


@dataclass(frozen=True)
class TargetBatch:
    mortality: torch.Tensor
    los: torch.Tensor
    deterioration: torch.Tensor
    icp: torch.Tensor
    gose: torch.Tensor
    mortality_mask: torch.Tensor
    los_mask: torch.Tensor
    deterioration_mask: torch.Tensor
    icp_mask: torch.Tensor
    gose_mask: torch.Tensor


@dataclass(frozen=True)
class StreamOutput:
    states: torch.Tensor
    uncertainty: torch.Tensor
    gate: torch.Tensor
    defer: torch.Tensor
    mortality: torch.Tensor
    los: torch.Tensor
    deterioration: torch.Tensor
    icp: torch.Tensor
    gose: torch.Tensor


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    device: str
    precision: str
    world_size: int
    batch_size_per_gpu: int
    grad_accum: int
    effective_batch: int
    epochs: int
    steps_per_epoch: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    scheduler: str
    optimizer: str
    clip_grad_norm: float
    state_dim: int
    fusion_dim: int
    tabular_dim: int
    temporal_dim: int
    text_dim: int
    waveform_dim: int
    hidden_dim: int
    horizons: list[int]
    miscoverage: float
    gate_temperature: float
    carry_decay: float
    defer_threshold: float
    lambda_mortality: float
    lambda_los: float
    lambda_deterioration: float
    lambda_icp: float
    lambda_gose: float
    train_split: float
    validation_split: float
    test_split: float
    repeats: int
    checkpoint_every: int
