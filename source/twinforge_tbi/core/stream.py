import torch
from torch import nn

from twinforge_tbi.common.types import StreamOutput, TensorBatch
from twinforge_tbi.core.heads import TaskHeads
from twinforge_tbi.core.update import GatedStateUpdate
from twinforge_tbi.signals.encoders import MultimodalFusion


class StreamingTwin(nn.Module):
    def __init__(
        self,
        tabular_dim: int,
        temporal_dim: int,
        text_dim: int,
        waveform_dim: int,
        hidden_dim: int,
        fusion_dim: int,
        state_dim: int,
        carry_decay: float,
        gate_temperature: float,
        defer_threshold: float,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.defer_threshold = defer_threshold
        self.fusion = MultimodalFusion(
            tabular_dim, temporal_dim, text_dim, waveform_dim, hidden_dim, fusion_dim
        )
        self.update = GatedStateUpdate(state_dim, fusion_dim, carry_decay, gate_temperature)
        self.heads = TaskHeads(state_dim)

    def initial_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.state_dim, device=device)

    def forward(self, batch: TensorBatch) -> StreamOutput:
        fused = self.fusion(
            batch.tabular, batch.temporal, batch.text, batch.waveform, batch.delta, batch.missing
        )
        b, t, _ = fused.shape
        state = self.initial_state(b, fused.device)
        states = []
        uncertainties = []
        gates = []
        logits: dict[str, list[torch.Tensor]] = {
            "mortality": [],
            "los": [],
            "deterioration": [],
            "icp": [],
            "gose": [],
        }
        for step in range(t):
            missing_rate = batch.missing[:, step].mean(dim=-1, keepdim=True)
            state, uncertainty, gate = self.update(state, fused[:, step], missing_rate)
            heads = self.heads(state)
            states.append(state)
            uncertainties.append(uncertainty)
            gates.append(gate)
            for name, value in heads.items():
                logits[name].append(value)
        state_stack = torch.stack(states, dim=1)
        uncertainty_stack = torch.stack(uncertainties, dim=1)
        gate_stack = torch.stack(gates, dim=1)
        defer = uncertainty_stack > self.defer_threshold
        return StreamOutput(
            states=state_stack,
            uncertainty=uncertainty_stack,
            gate=gate_stack,
            defer=defer,
            mortality=torch.stack(logits["mortality"], dim=1),
            los=torch.stack(logits["los"], dim=1),
            deterioration=torch.stack(logits["deterioration"], dim=1),
            icp=torch.stack(logits["icp"], dim=1),
            gose=torch.stack(logits["gose"], dim=1),
        )
