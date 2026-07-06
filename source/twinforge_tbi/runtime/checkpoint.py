from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    data = torch.load(Path(path), map_location="cpu")
    if not isinstance(data, dict):
        raise TypeError("checkpoint payload must be a mapping")
    return data
