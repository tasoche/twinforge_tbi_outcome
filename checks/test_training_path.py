from twinforge_tbi.common.config import read_config
from twinforge_tbi.common.seed import set_seed
from twinforge_tbi.ingest.extractors import synthetic_batch
from twinforge_tbi.runtime.trainer import TwinTrainer


def test_two_training_steps() -> None:
    cfg = read_config("settings/check.yaml")
    set_seed(cfg.seed)
    trainer = TwinTrainer(cfg)
    dims = (cfg.tabular_dim, cfg.temporal_dim, cfg.text_dim, cfg.waveform_dim)
    x1, y1 = synthetic_batch(cfg.batch_size_per_gpu, 4, dims, cfg.seed)
    x2, y2 = synthetic_batch(cfg.batch_size_per_gpu, 4, dims, cfg.seed)
    first = trainer.step(x1, y1).loss
    second = trainer.step(x2, y2).loss
    assert second <= first + 0.5
