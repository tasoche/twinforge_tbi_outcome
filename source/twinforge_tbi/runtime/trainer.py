from dataclasses import dataclass
from typing import cast

import torch

from twinforge_tbi.common.types import StreamOutput, TargetBatch, TensorBatch, TrainConfig
from twinforge_tbi.core.stream import StreamingTwin
from twinforge_tbi.criteria.multitask import LossWeights, MaskedMultitaskLoss
from twinforge_tbi.runtime.optim import build_optimizer, build_scheduler


@dataclass(frozen=True)
class TrainStepResult:
    loss: float
    parts: dict[str, float]


class TwinTrainer:
    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.device = torch.device(
            config.device if config.device == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.model = StreamingTwin(
            config.tabular_dim,
            config.temporal_dim,
            config.text_dim,
            config.waveform_dim,
            config.hidden_dim,
            config.fusion_dim,
            config.state_dim,
            config.carry_decay,
            config.gate_temperature,
            config.defer_threshold,
        ).to(self.device)
        self.loss = MaskedMultitaskLoss(
            LossWeights(
                config.lambda_mortality,
                config.lambda_los,
                config.lambda_deterioration,
                config.lambda_icp,
                config.lambda_gose,
            )
        )
        self.optimizer = build_optimizer(
            self.model.parameters(), config.learning_rate, config.weight_decay
        )
        self.scheduler = build_scheduler(
            self.optimizer, config.warmup_steps, config.epochs * config.steps_per_epoch
        )

    def move_x(self, batch: TensorBatch) -> TensorBatch:
        return TensorBatch(*(value.to(self.device) for value in batch.__dict__.values()))

    def move_y(self, batch: TargetBatch) -> TargetBatch:
        return TargetBatch(*(value.to(self.device) for value in batch.__dict__.values()))

    def step(self, x: TensorBatch, y: TargetBatch) -> TrainStepResult:
        self.model.train()
        xb = self.move_x(x)
        yb = self.move_y(y)
        self.optimizer.zero_grad(set_to_none=True)
        output = self.model(xb)
        loss, parts = self.loss(output, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        return TrainStepResult(
            float(loss.detach().cpu().item()),
            {k: float(v.detach().cpu().item()) for k, v in parts.items()},
        )

    @torch.no_grad()
    def predict(self, x: TensorBatch) -> StreamOutput:
        self.model.eval()
        return cast(StreamOutput, self.model(self.move_x(x)))
