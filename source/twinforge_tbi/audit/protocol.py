from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationArm:
    name: str
    development_overlap: bool
    transport: str
    repeats: int
    primary: bool


def validation_arms() -> tuple[ValidationArm, ...]:
    return (
        ValidationArm("MIMIC internal patient-disjoint fold", True, "internal", 20, False),
        ValidationArm("MIMIC to eICU", False, "level_a_forward", 20, False),
        ValidationArm("eICU to MIMIC", False, "level_a_reverse", 20, False),
        ValidationArm("Prospective four-centre cohort", False, "deployment_population", 20, True),
    )


def primary_success(coverage: float, nominal: float = 0.90) -> bool:
    return nominal - coverage <= 0.02
