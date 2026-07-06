from dataclasses import dataclass
from enum import StrEnum


class CohortRole(StrEnum):
    DEVELOPMENT = "development"
    INTERNAL_TEST = "internal_test"
    EXTERNAL_TRANSPORT = "external_transport"
    PROSPECTIVE = "prospective"


@dataclass(frozen=True)
class DatasetContract:
    name: str
    version: str
    role: CohortRole
    credentialed: bool
    has_tabular: bool
    has_temporal: bool
    has_text: bool
    has_waveform: bool
    has_gose: bool
    url: str


def cohort_contracts() -> tuple[DatasetContract, ...]:
    return (
        DatasetContract(
            "MIMIC-IV",
            "3.1",
            CohortRole.DEVELOPMENT,
            True,
            True,
            True,
            True,
            True,
            False,
            "https://physionet.org/content/mimiciv/3.1/",
        ),
        DatasetContract(
            "MIMIC-IV-Note",
            "2.2",
            CohortRole.DEVELOPMENT,
            True,
            False,
            False,
            True,
            False,
            False,
            "https://physionet.org/content/mimic-iv-note/2.2/",
        ),
        DatasetContract(
            "eICU-CRD",
            "2.0",
            CohortRole.EXTERNAL_TRANSPORT,
            True,
            True,
            True,
            False,
            False,
            False,
            "https://physionet.org/content/eicu-crd/2.0/",
        ),
        DatasetContract(
            "Prospective neurocritical cohort",
            "governed",
            CohortRole.PROSPECTIVE,
            False,
            True,
            True,
            True,
            True,
            True,
            "restricted",
        ),
    )


def traumatic_brain_injury_icd_prefixes() -> tuple[str, ...]:
    return ("800", "801", "802", "803", "804", "850", "851", "852", "853", "854", "S06", "S02")


def is_tbi_code(code: str) -> bool:
    compact = code.replace(".", "").upper()
    return any(compact.startswith(prefix) for prefix in traumatic_brain_injury_icd_prefixes())
