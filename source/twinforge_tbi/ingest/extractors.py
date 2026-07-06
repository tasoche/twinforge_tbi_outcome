from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

from twinforge_tbi.common.types import TargetBatch, TensorBatch
from twinforge_tbi.ingest.cohorts import is_tbi_code


@dataclass(frozen=True)
class AdmissionRecord:
    subject_id: int
    stay_id: int
    age: float
    sex: int
    gcs: float
    diagnosis_codes: tuple[str, ...]
    monitored_icp: bool


def filter_tbi_admissions(records: Iterable[AdmissionRecord]) -> list[AdmissionRecord]:
    return [
        record for record in records if any(is_tbi_code(code) for code in record.diagnosis_codes)
    ]


def severity_stratum(gcs: torch.Tensor) -> torch.Tensor:
    severe = gcs <= 5
    moderate = (gcs > 5) & (gcs <= 12)
    mild = gcs > 12
    return severe.long() * 0 + moderate.long() * 1 + mild.long() * 2


def age_stratum(age: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(age, torch.tensor([40.0, 70.0], device=age.device))


def synthetic_batch(
    batch: int, time: int, cfg_dims: tuple[int, int, int, int], seed: int
) -> tuple[TensorBatch, TargetBatch]:
    rng = np.random.default_rng(seed)
    td, vd, xd, wd = cfg_dims
    tab = torch.tensor(rng.normal(size=(batch, time, td)), dtype=torch.float32)
    tmp = torch.tensor(rng.normal(size=(batch, time, vd)), dtype=torch.float32)
    txt = torch.tensor(rng.normal(size=(batch, time, xd)), dtype=torch.float32)
    wav = torch.tensor(rng.normal(size=(batch, time, wd)), dtype=torch.float32)
    delta = torch.tensor(rng.uniform(0.0, 6.0, size=(batch, time, 1)), dtype=torch.float32)
    miss = torch.tensor(rng.binomial(1, 0.15, size=(batch, time, 4)), dtype=torch.float32)
    horizon = torch.tensor(rng.choice([6, 12, 24, 48, 72], size=(batch, time)), dtype=torch.long)
    gcs = torch.tensor(rng.uniform(3.0, 15.0, size=(batch,)), dtype=torch.float32)
    strata = severity_stratum(gcs).unsqueeze(1).repeat(1, time)
    signal = tab.mean(dim=(1, 2)) + tmp.mean(dim=(1, 2)) * 0.7 + wav.mean(dim=(1, 2)) * 0.5
    mortality = (signal > signal.median()).float()
    los = torch.relu(signal * 2.0 + 10.0).float()
    deterioration = (
        signal + torch.tensor(rng.normal(size=batch), dtype=torch.float32) * 0.2 > 0
    ).float()
    icp = (wav.mean(dim=(1, 2)) > 0).float()
    gose = (signal < signal.quantile(0.6)).float()
    ones = torch.ones(batch)
    batch_x = TensorBatch(tab, tmp, txt, wav, delta, miss, horizon, strata)
    batch_y = TargetBatch(mortality, los, deterioration, icp, gose, ones, ones, ones, ones, ones)
    return batch_x, batch_y
