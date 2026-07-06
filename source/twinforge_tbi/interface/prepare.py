import argparse
from pathlib import Path

from twinforge_tbi.ingest.cohorts import cohort_contracts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="dataset_sources.txt")
    args = parser.parse_args()
    source_text = Path(args.sources).read_text(encoding="utf-8")
    names = {contract.name for contract in cohort_contracts()}
    missing = [
        name
        for name in names
        if name != "Prospective neurocritical cohort" and name not in source_text
    ]
    if missing:
        raise SystemExit("missing dataset source entries")


if __name__ == "__main__":
    main()
