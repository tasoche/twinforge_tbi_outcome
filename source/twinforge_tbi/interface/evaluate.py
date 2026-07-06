import argparse
import logging

import torch

from twinforge_tbi.audit.tables import mortality_table, prospective_table
from twinforge_tbi.common.config import read_config
from twinforge_tbi.common.seed import set_seed
from twinforge_tbi.ingest.extractors import synthetic_batch
from twinforge_tbi.runtime.trainer import TwinTrainer
from twinforge_tbi.scoring.metrics import binary_scores

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="settings/check.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = read_config(args.config)
    set_seed(config.seed)
    trainer = TwinTrainer(config)
    dims = (config.tabular_dim, config.temporal_dim, config.text_dim, config.waveform_dim)
    x, y = synthetic_batch(config.batch_size_per_gpu, 5, dims, config.seed + 99)
    output = trainer.predict(x)
    scores = binary_scores(output.mortality[:, -1], y.mortality)
    LOGGER.info("local_mortality_auroc=%.6f", scores.auroc)
    LOGGER.info(
        "retrospective_rows=%s prospective_rows=%s",
        len(mortality_table()),
        len(prospective_table()),
    )
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
