import argparse
import logging

from twinforge_tbi.common.config import read_config
from twinforge_tbi.common.seed import set_seed
from twinforge_tbi.ingest.extractors import synthetic_batch
from twinforge_tbi.runtime.trainer import TwinTrainer

LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="settings/main.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = read_config(args.config)
    set_seed(config.seed)
    trainer = TwinTrainer(config)
    dims = (config.tabular_dim, config.temporal_dim, config.text_dim, config.waveform_dim)
    for step in range(config.steps_per_epoch):
        x, y = synthetic_batch(config.batch_size_per_gpu, 6, dims, config.seed + step)
        result = trainer.step(x, y)
        if step + 1 >= min(config.steps_per_epoch, 2):
            LOGGER.info("step=%s loss=%.6f", step + 1, result.loss)
            break


if __name__ == "__main__":
    main()
