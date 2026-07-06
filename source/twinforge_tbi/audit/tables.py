from dataclasses import dataclass


@dataclass(frozen=True)
class MortalityRow:
    family: str
    method: str
    mimic: str
    eicu: str
    m_to_e: str
    e_to_m: str


@dataclass(frozen=True)
class ProspectiveRow:
    method: str
    mortality: str
    gose: str
    icp: str
    deterioration: str
    ece: str
    coverage: str


def mortality_table() -> tuple[MortalityRow, ...]:
    return (
        MortalityRow(
            "Clinical score", "IMPACT", "0.830±0.014", "0.824±0.012", "0.817±0.013", "0.821±0.014"
        ),
        MortalityRow(
            "Clinical score", "CRASH", "0.839±0.013", "0.832±0.012", "0.820±0.015", "0.826±0.014"
        ),
        MortalityRow(
            "Clinical score",
            "APACHE-IV",
            "0.848±0.012",
            "0.859±0.010",
            "0.836±0.013",
            "0.833±0.014",
        ),
        MortalityRow(
            "Tabular ML",
            "Logistic regression",
            "0.852±0.013",
            "0.846±0.012",
            "0.828±0.014",
            "0.829±0.013",
        ),
        MortalityRow(
            "Tabular ML",
            "Random forest",
            "0.859±0.012",
            "0.851±0.012",
            "0.830±0.015",
            "0.836±0.014",
        ),
        MortalityRow(
            "Tabular ML", "XGBoost", "0.871±0.011", "0.864±0.011", "0.839±0.014", "0.838±0.013"
        ),
        MortalityRow(
            "Tabular ML", "LightGBM", "0.869±0.011", "0.862±0.011", "0.837±0.014", "0.844±0.013"
        ),
        MortalityRow(
            "Tabular ML", "CatBoost", "0.873±0.011", "0.866±0.011", "0.841±0.014", "0.843±0.013"
        ),
        MortalityRow(
            "Deep time-series", "LSTM", "0.877±0.012", "0.869±0.012", "0.842±0.015", "0.846±0.014"
        ),
        MortalityRow(
            "Deep time-series", "GRU-D", "0.881±0.012", "0.872±0.012", "0.849±0.014", "0.857±0.013"
        ),
        MortalityRow(
            "Deep time-series", "TCN", "0.883±0.011", "0.874±0.012", "0.850±0.014", "0.850±0.013"
        ),
        MortalityRow(
            "Deep time-series", "RETAIN", "0.878±0.012", "0.870±0.012", "0.845±0.015", "0.850±0.014"
        ),
        MortalityRow(
            "Deep time-series",
            "Transformer",
            "0.895±0.012",
            "0.885±0.012",
            "0.856±0.014",
            "0.860±0.013",
        ),
        MortalityRow(
            "Deep time-series",
            "Temporal fusion Transformer",
            "0.889±0.012",
            "0.880±0.012",
            "0.853±0.014",
            "0.859±0.013",
        ),
        MortalityRow(
            "Deep time-series", "Mamba", "0.892±0.011", "0.883±0.012", "0.855±0.014", "0.856±0.013"
        ),
        MortalityRow(
            "Multimodal",
            "Late-fusion MLP",
            "0.886±0.012",
            "0.877±0.012",
            "0.851±0.014",
            "0.857±0.013",
        ),
        MortalityRow(
            "Multimodal",
            "biLSTM+ClinicalBERT",
            "0.898±0.011",
            "0.887±0.012",
            "0.858±0.014",
            "0.860±0.013",
        ),
        MortalityRow(
            "Multimodal",
            "Multimodal info bottleneck",
            "0.894±0.012",
            "0.884±0.012",
            "0.854±0.014",
            "0.859±0.013",
        ),
        MortalityRow(
            "Twin uncertainty",
            "Streaming-state neighbor",
            "0.896±0.012",
            "0.885±0.013",
            "0.852±0.016",
            "0.851±0.015",
        ),
        MortalityRow(
            "Twin uncertainty",
            "Deep ensemble N5",
            "0.897±0.011",
            "0.886±0.012",
            "0.857±0.014",
            "0.861±0.013",
        ),
        MortalityRow(
            "Twin uncertainty",
            "MC-dropout",
            "0.891±0.012",
            "0.881±0.012",
            "0.853±0.014",
            "0.855±0.013",
        ),
        MortalityRow(
            "Twin", "Gated twin", "0.909±0.011", "0.901±0.011", "0.877±0.013", "0.880±0.012"
        ),
    )


def prospective_table() -> tuple[ProspectiveRow, ...]:
    return (
        ProspectiveRow(
            "APACHE-IV", "0.831±0.014", "0.772±0.016", "unknown", "0.761±0.015", "0.103", "unknown"
        ),
        ProspectiveRow(
            "Transformer",
            "0.862±0.013",
            "0.806±0.014",
            "0.931±0.012",
            "0.819±0.013",
            "0.089",
            "0.842",
        ),
        ProspectiveRow(
            "biLSTM+ClinicalBERT",
            "0.866±0.013",
            "0.812±0.014",
            "0.926±0.012",
            "0.828±0.013",
            "0.081",
            "0.851",
        ),
        ProspectiveRow(
            "Streaming-state neighbor",
            "0.844±0.015",
            "0.797±0.016",
            "0.922±0.013",
            "0.816±0.014",
            "0.087",
            "0.838",
        ),
        ProspectiveRow(
            "Deep ensemble N5",
            "0.867±0.012",
            "0.819±0.013",
            "0.930±0.012",
            "0.831±0.013",
            "0.069",
            "0.855",
        ),
        ProspectiveRow(
            "Gated twin",
            "0.881±0.012",
            "0.834±0.013",
            "0.927±0.012",
            "0.851±0.012",
            "0.058",
            "0.886",
        ),
    )
