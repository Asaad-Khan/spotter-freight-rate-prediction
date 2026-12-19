"""Check the four supplied files before modeling or after generating predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

import score

DATA = Path(__file__).resolve().parent / "data"
LOAD_FEATURES = """
load_id pickup delivery pickup_lat pickup_lon delivery_lat delivery_lon
distance equipment weight date market_index quote_signal
""".split()
FILES = {
    "train_test.csv": (48_000, LOAD_FEATURES + ["posted_rate"]),
    "validation.csv": (score.EXPECTED_ROWS, LOAD_FEATURES),
    "validation_predictions_template.csv": (score.EXPECTED_ROWS, ["load_id", "predicted_rate"]),
    "december_chart_inputs.csv": (
        31, "pickup delivery distance equipment weight date predicted_rate".split()
    ),
}
PERIODS = {
    "train_test.csv": ("2025-01-01", "2025-10-31"),
    "validation.csv": ("2025-11-01", "2025-12-31"),
}


def check_december(frame):
    """The chart may be entirely blank before inference or complete afterwards."""
    dates = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="coerce")
    if not pd.DatetimeIndex(dates.sort_values()).equals(score.DECEMBER_DATES):
        raise ValueError("Expected each December 2025 date exactly once.")
    fixed = {"pickup": score.FIXED_PICKUP, "delivery": score.FIXED_DELIVERY,
             "equipment": score.FIXED_EQUIPMENT, "distance": score.FIXED_DISTANCE,
             "weight": score.FIXED_WEIGHT}
    for field, expected in fixed.items():
        if frame[field].isna().any() or not frame[field].eq(expected).all():
            raise ValueError(f"December {field} must be {expected}.")
    if frame.predicted_rate.isna().all():
        return "blank"
    rates = pd.to_numeric(frame.predicted_rate, errors="coerce")
    if not np.isfinite(rates).all() or rates.le(0).any():
        raise ValueError("December requires either 31 blank rates or 31 finite positive rates.")
    return "complete"


def check_shipments(name, frame):
    dates = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="coerce")
    first, last = PERIODS[name]
    if not pd.DatetimeIndex(dates.unique()).sort_values().equals(pd.date_range(first, last)):
        raise ValueError(f"{name} must contain the dates {first} through {last}, with no gaps or extras.")
    print(f"Date range: {first} to {last}")
    for field in ("pickup", "delivery", "equipment"):
        if frame[field].astype("string").fillna("").str.strip().eq("").any():
            raise ValueError(f"{name} contains a missing {field}.")
    bounds = {"pickup_lat": 90, "delivery_lat": 90, "pickup_lon": 180, "delivery_lon": 180}
    for column in [*bounds, "distance", "weight", "market_index", "posted_rate", "quote_signal"]:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        # The pipeline imputes missing weights and indices and repairs weight signs.
        optional = column in {"weight", "market_index", "quote_signal"}
        observed = values[frame[column].notna()] if optional else values
        if not np.isfinite(observed).all():
            raise ValueError(f"{name} has an invalid or missing {column}.")
        if column in bounds and observed.abs().gt(bounds[column]).any():
            raise ValueError(f"{name} has an out-of-range {column}.")
        if column in {"distance", "posted_rate", "market_index"} and observed.le(0).any():
            raise ValueError(f"{name} has a nonpositive {column}.")
    print(f"Nonpositive weights: {pd.to_numeric(frame.weight).le(0).sum():,}")


def audit_file(name, frame):
    rows, columns = FILES[name]
    if len(frame) != rows or list(frame) != columns:
        raise ValueError(f"Check {name}. Expected {rows:,} rows and columns {columns} in order.")
    if "load_id" in frame:
        if frame.load_id.astype("string").fillna("").str.strip().eq("").any() or not frame.load_id.is_unique:
            raise ValueError(f"{name} contains missing or duplicate load IDs.")
    missing = frame.isna().sum()
    print(f"\n{name} | {len(frame):,} rows | expected columns and order")
    print(f"Missing values by column: {missing[missing > 0].to_dict()}")
    print(f"Exact duplicate rows: {frame.duplicated().sum():,}")
    if name in PERIODS:
        check_shipments(name, frame)
    elif name == "december_chart_inputs.csv":
        print(f"December rates: {check_december(frame)}")
    elif frame.predicted_rate.notna().any():
        score.validate_predictions(frame)


def check_ids(train, validation, template):
    if train & validation:
        raise ValueError("Training and validation IDs overlap.")
    if validation != template or validation != score.EXPECTED_IDS:
        raise ValueError("Validation and template must both contain the exact expected load IDs.")


def main():
    ids = {}
    for name in FILES:
        frame = pd.read_csv(DATA / name)
        audit_file(name, frame)
        if "load_id" in frame:
            ids[name] = set(frame.load_id)
    check_ids(ids["train_test.csv"], ids["validation.csv"], ids["validation_predictions_template.csv"])
    print("\nPASS - all four input files and cross-file IDs checked.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Input audit failed: {exc}") from exc
