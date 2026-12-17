"""Evaluate missing-index strategies, then price the fixed December load.

Step 12 stages the completed CSV and a chart preview under reports/december.
The two-file scorer is run separately once the submission predictions exist.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score
from boosting import THREADS
from ensemble import ROOT, frozen_model
from evaluate_holdout import verify_frozen
from explore_geography import city_points
from validation import (FEATURES, SOURCE, TARGET, fit_model, load_development, metrics,
                        predict, temporal_splits)

OUTPUT = ROOT / "reports" / "december"
TEMPLATE = ROOT / "data" / "december_chart_inputs.csv"
VALIDATION = ROOT / "data" / "validation.csv"
FIELDS = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
RATE = "predicted_rate"


def restore_features(history, rows):
    """Look up the challenge's coordinates across both endpoint roles."""
    if not rows.index.is_unique or rows.date.isna().any():
        raise ValueError("Expected unique row keys and valid shipment dates.")
    x = rows[FIELDS].copy()
    points = city_points(history).set_index("city")
    if not points.index.is_unique:
        raise ValueError("Multiple coordinate pairs for the same training city.")
    if not (points.latitude.between(-90, 90) & points.longitude.between(-180, 180)).all():
        raise ValueError("Invalid training coordinates.")
    for role in ("pickup", "delivery"):
        missing = ~x[role].isin(points.index)
        if missing.any():
            raise ValueError(f"Unknown {role} city in chart inputs.")
        x[role + "_lat"] = x[role].map(points.latitude)
        x[role + "_lon"] = x[role].map(points.longitude)
    x["market_index"] = np.nan
    return x[FEATURES]


def daily_market(source):
    """Only the date and observed market index contribute to these aggregates."""
    index = source.market_index.dropna()
    if source.date.isna().any() or not np.isfinite(index).all() or index.le(0).any():
        raise ValueError("Invalid date or market index.")
    return source.groupby("date").market_index.agg(["count", "sum", "mean"])


def other_loads(source):
    """Leave the focal load out, even when its own index is observed."""
    daily = daily_market(source)
    seen = source.market_index.notna()
    n = source.date.map(daily["count"]) - seen.astype(int)
    total = source.date.map(daily["sum"]) - source.market_index.fillna(0)
    return total / n.where(n.gt(0))


def with_market(model, x, index):
    """A missing daily estimate falls back to the fitted weekday/global median."""
    if not x.index.equals(index.index):
        raise ValueError("Market estimates are out of order.")
    values = model.predict(x.assign(market_index=index).reset_index(drop=True), peers=False)
    if not np.isfinite(values).all() or (values <= 0).any() or values.shape != (len(x),):
        raise ValueError("Expected one finite positive prediction per load.")
    return pd.Series(values, index=x.index)


def backtest():
    """Use January-August labels only, before the full-history refit."""
    parts = []
    for name, past, future in temporal_splits(load_development()):
        model = fit_model(frozen_model, past)
        x = restore_features(past, future[FIELDS])
        coords = [c for c in FEATURES if c.endswith(("_lat", "_lon"))]
        if not x[coords].equals(future[coords]):
            raise ValueError("Reconstructed coordinates differ from the original inputs.")
        peers = other_loads(future[["date", "market_index"]])
        # The supplied-index run is a reference. The two practical options
        # below both discard each focal load's own observed market index.
        predictions = {
            "Supplied inputs": predict(model, future),
            "Historical weekday": with_market(model, x, x.market_index),
            "Same-day peers": with_market(model, x, peers),
        }
        similar = (x.equipment.eq("Dry Van") & x.distance.between(300, 450)
                   & x.weight.between(24000, 40000))
        parts.append(pd.DataFrame({"window": name, "similar": similar, "actual": future[TARGET],
                                   **predictions}))
    data = pd.concat(parts, verify_integrity=True)
    methods = data.columns.drop(["window", "similar", "actual"])
    rows = []
    for label, batch in [*data.groupby("window", sort=False), ("Pooled", data)]:
        for group, sample in [("All", batch), ("Similar Dry Van", batch[batch.similar])]:
            for method in methods:
                rows.append({"window": label, "segment": group, "method": method,
                             **metrics(sample.actual, sample[method])})
    return pd.DataFrame(rows)


def load_history(path=SOURCE):
    """Use the complete labeled history only after model selection is finished."""
    history = pd.read_csv(path, usecols=["load_id", *FEATURES, TARGET], parse_dates=["date"])
    days = pd.DatetimeIndex(history.date.unique()).sort_values()
    if len(history) != 48000 or not days.equals(pd.date_range("2025-01-01", "2025-10-31")):
        raise ValueError("Unexpected training size or date range.")
    if history.load_id.isna().any() or history.load_id.duplicated().any():
        raise ValueError("Missing or duplicate training IDs.")
    if not np.isfinite(history[TARGET]).all() or history[TARGET].le(0).any():
        raise ValueError("Training rates must be finite and positive.")
    return history.sort_values(["date", "load_id"]).set_index("load_id")


def load_market(path=VALIDATION):
    source = pd.read_csv(path, usecols=["load_id", "date", "market_index"], parse_dates=["date"])
    if len(source) != score.EXPECTED_ROWS or set(source.load_id) != score.EXPECTED_IDS:
        raise ValueError("Validation ID set differs from the supplied batch.")
    return source[["date", "market_index"]]


def forecast_december(model, history, template, source):
    """Only date varies on the supplied route. Keep all six original fields."""
    if list(template.columns) != [*FIELDS, RATE]:
        raise ValueError("Unexpected December columns or order.")
    dates = pd.to_datetime(template.date, format="%Y-%m-%d", errors="raise")
    if not pd.DatetimeIndex(dates.sort_values()).equals(score.DECEMBER_DATES):
        raise ValueError("Expected each December 2025 date exactly once.")
    x = restore_features(history, template.assign(date=dates))
    daily = daily_market(source[["date", "market_index"]])
    estimate = dates.map(daily["mean"])
    rates = with_market(model, x, estimate)
    completed = template.copy()
    completed[RATE] = rates.round(2)
    score.validate_december(completed)
    audit = pd.DataFrame({"date": dates,
                          "observed_indices": dates.map(daily["count"]).fillna(0).astype(int),
                          "historical_fallback": estimate.isna()})
    return completed, audit.sort_values("date")


def main():
    verify_frozen()
    template = pd.read_csv(TEMPLATE)
    with threadpool_limits(limits=THREADS):
        print("Checking the missing-index strategy on May-August loads.", flush=True)
        checks = backtest()
        print(checks.loc[checks.segment.eq("All"), ["window", "method", "loads", "mae"]]
              .round(3).to_string(index=False))
        print("Refitting the frozen ensemble on January-October.", flush=True)
        history = load_history()
        model = fit_model(frozen_model, history)
        completed, audit = forecast_december(model, history, template, load_market())
        # Measure how much the calendar alone changes the output. No part
        # of this diagnostic is used to modify the 31 predictions.
        rows = template.assign(date=pd.to_datetime(template.date))
        fixed = pd.Series(model.market.median, index=rows.index)
        calendar = with_market(model, restore_features(history, rows), fixed)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUTPUT / "december_backtest.csv", index=False, float_format="%.6f")
    audit.to_csv(OUTPUT / "december_coverage.csv", index=False)
    path = OUTPUT / TEMPLATE.name
    completed.to_csv(path, index=False, float_format="%.2f")
    saved = pd.read_csv(path)
    pd.testing.assert_frame_equal(saved[FIELDS], template[FIELDS], check_dtype=False, check_exact=True)
    chart = score.validate_december(saved)
    score.save_december_chart(chart, OUTPUT / "december_preview.png")
    prices = chart[RATE]
    print(f"Validated {len(chart)} dates. Historical fallbacks: {audit.historical_fallback.sum()}.")
    print(f"Minimum ${prices.min():.2f} | mean ${prices.mean():.2f} | maximum ${prices.max():.2f}")
    print(f"Range with same-day market indices: ${prices.max() - prices.min():.2f}. "
          f"Range with a constant training median: ${calendar.max() - calendar.min():.2f}.")
    print(f"Staged December outputs in {OUTPUT}. The original template is unchanged.")


if __name__ == "__main__":
    main()
