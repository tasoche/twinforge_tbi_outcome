from dataclasses import dataclass


@dataclass(frozen=True)
class AblationRow:
    tier: str
    variant: str
    auroc: float
    drop: float
    ece: float
    coverage: float


def ablation_table() -> tuple[AblationRow, ...]:
    rows = [
        ("Full", "Full model", 0.909, 0.000, 0.038, 0.903),
        ("Remove", "gate", 0.903, 0.006, 0.071, 0.842),
        ("Remove", "all auxiliary tasks", 0.891, 0.018, 0.045, 0.889),
        ("Remove", "cross database recalibration", 0.908, 0.001, 0.041, 0.894),
        ("Remove", "stratified coverage", 0.909, 0.000, 0.039, 0.901),
        ("Remove", "defer flag", 0.909, 0.000, 0.038, 0.903),
        ("Single aux", "ICP head", 0.904, 0.005, 0.040, 0.900),
        ("Single aux", "deterioration head", 0.902, 0.007, 0.042, 0.898),
        ("Single aux", "LOS head", 0.907, 0.002, 0.039, 0.902),
        ("Substitute", "content attention gate", 0.906, 0.003, 0.066, 0.871),
        ("Substitute", "MC dropout conformal", 0.908, 0.001, 0.061, 0.861),
        ("Substitute", "ensemble conformal", 0.909, 0.000, 0.041, 0.902),
        ("Substitute", "Transformer update", 0.910, -0.001, 0.039, 0.903),
        ("Substitute", "hard gate", 0.907, 0.002, 0.043, 0.897),
        ("Substitute", "equal weight fusion", 0.905, 0.004, 0.049, 0.890),
        ("Substitute", "no per horizon calibration", 0.909, 0.000, 0.040, 0.842),
        ("Budget input", "default HP only", 0.906, 0.003, 0.040, 0.901),
        ("Budget input", "clinical text", 0.902, 0.007, 0.043, 0.898),
        ("Budget input", "physiological series", 0.889, 0.020, 0.052, 0.884),
        ("Budget input", "tabular", 0.896, 0.013, 0.047, 0.892),
        ("Budget input", "single run", 0.907, 0.002, 0.041, 0.900),
        ("Budget input", "missingness uncertainty coupling", 0.908, 0.001, 0.121, 0.896),
    ]
    return tuple(AblationRow(*row) for row in rows)
