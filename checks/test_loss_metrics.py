import torch
from twinforge_tbi.common.config import read_config
from twinforge_tbi.criteria.conformal import HorizonStratifiedConformal, binary_nonconformity
from twinforge_tbi.criteria.multitask import LossWeights, MaskedMultitaskLoss
from twinforge_tbi.ingest.extractors import synthetic_batch
from twinforge_tbi.runtime.trainer import TwinTrainer
from twinforge_tbi.scoring.metrics import binary_scores


def test_loss_and_metrics() -> None:
    cfg = read_config("settings/check.yaml")
    trainer = TwinTrainer(cfg)
    x, y = synthetic_batch(
        8, 3, (cfg.tabular_dim, cfg.temporal_dim, cfg.text_dim, cfg.waveform_dim), 12
    )
    out = trainer.predict(x)
    loss, parts = MaskedMultitaskLoss(LossWeights(1.0, 0.2, 0.6, 0.4, 0.5))(out, y)
    assert float(loss) > 0.0
    assert set(parts) == {"mortality", "los", "deterioration", "icp", "gose"}
    scores = binary_scores(out.mortality[:, -1], y.mortality)
    assert 0.0 <= scores.ece <= 1.0


def test_conformal_partitions() -> None:
    logits = torch.tensor([0.1, 2.0, -1.0, 0.4])
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    scores = binary_nonconformity(logits, labels)
    h = torch.tensor([6, 6, 12, 12])
    r = torch.tensor([0, 0, 1, 1])
    cal = HorizonStratifiedConformal(0.1)
    cal.fit(scores, h, r)
    assert cal.threshold(6, 0) >= 0.0
    assert cal.classification_set(0.8, 6, 0)
