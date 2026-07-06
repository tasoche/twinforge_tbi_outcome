from pathlib import Path
from typing import Any

import yaml

from twinforge_tbi.common.types import TrainConfig


def read_config(path: str | Path) -> TrainConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TrainConfig(**data)


def as_dict(config: TrainConfig) -> dict[str, Any]:
    return dict(config.__dict__)
