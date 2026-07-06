import torch
from twinforge_tbi.common.config import read_config
from twinforge_tbi.core.stream import StreamingTwin
from twinforge_tbi.ingest.extractors import synthetic_batch


def test_stream_shapes() -> None:
    cfg = read_config("settings/check.yaml")
    model = StreamingTwin(
        cfg.tabular_dim,
        cfg.temporal_dim,
        cfg.text_dim,
        cfg.waveform_dim,
        cfg.hidden_dim,
        cfg.fusion_dim,
        cfg.state_dim,
        cfg.carry_decay,
        cfg.gate_temperature,
        cfg.defer_threshold,
    )
    x, _ = synthetic_batch(
        3, 4, (cfg.tabular_dim, cfg.temporal_dim, cfg.text_dim, cfg.waveform_dim), 11
    )
    out = model(x)
    assert out.states.shape == (3, 4, cfg.state_dim)
    assert out.mortality.shape == (3, 4)
    assert torch.all(out.gate >= 0)
    assert torch.all(out.gate <= 1)
