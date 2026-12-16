from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent / "data"

LOAD_FEATURES = """
load_id pickup delivery pickup_lat pickup_lon delivery_lat delivery_lon
distance equipment weight date market_index quote_signal
""".split()

FILES = {
    "train_test.csv": (48_000, LOAD_FEATURES + ["posted_rate"]),
    "validation.csv": (12_000, LOAD_FEATURES),
    "validation_predictions_template.csv": (
        12_000, ["load_id", "predicted_rate"]
    ),
    "december_chart_inputs.csv": (
        31, "pickup delivery distance equipment weight date predicted_rate".split()
    ),
}


def audit_file(name, frame, expected_rows, expected_columns):
    print(f"\n--- {name} ---")
    print(f"Rows: {len(frame):,} (expected {expected_rows:,})")
    print(f"Column names and order match: {list(frame.columns) == expected_columns}")
    print(f"Missing columns: {sorted(set(expected_columns) - set(frame.columns))}")
    print(f"Extra columns: {sorted(set(frame.columns) - set(expected_columns))}")

    missing = frame.isna().sum()
    print(f"Missing values by column: {missing[missing > 0].to_dict()}")
    print(f"Exact duplicate rows: {frame.duplicated().sum():,}")

    if "load_id" in frame:
        print(f"Duplicate load IDs beyond first occurrence: {frame['load_id'].duplicated().sum():,}")

    if "date" in frame:
        dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
        print(f"Date range: {dates.min()} to {dates.max()}")
        print(f"Missing or invalid dates: {dates.isna().sum():,}")

    for column in ("distance", "weight", "posted_rate", "market_index", "quote_signal"):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            invalid = frame[column].notna() & ~np.isfinite(values)
            nonpositive = np.isfinite(values) & (values <= 0)
            print(
                f"{column}: {invalid.sum():,} non-numeric or infinite, "
                f"{nonpositive.sum():,} finite values at or below zero"
            )


def main():
    frames = {}
    for name, (expected_rows, expected_columns) in FILES.items():
        frame = pd.read_csv(DATA / name)
        frames[name] = frame
        audit_file(name, frame, expected_rows, expected_columns)

    train = frames["train_test.csv"]
    validation = frames["validation.csv"]
    template = frames["validation_predictions_template.csv"]

    if all("load_id" in frame for frame in (train, validation, template)):
        train_ids = set(train["load_id"].dropna())
        validation_ids = set(validation["load_id"].dropna())
        template_ids = set(template["load_id"].dropna())

        print("\n--- Cross-file ID checks ---")
        print(f"Train/validation ID overlap: {len(train_ids & validation_ids):,}")
        print(f"Validation IDs missing from template: {len(validation_ids - template_ids):,}")
        print(f"Template IDs absent from validation: {len(template_ids - validation_ids):,}")


if __name__ == "__main__":
    main()