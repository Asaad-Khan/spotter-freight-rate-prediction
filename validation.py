"""Reproducible development splits, paired stress tests and regression metrics.

Run python validation.py to inspect the design. In a modeling script, use
scores, oof = evaluate(make_model), where make_model() returns a fresh
estimator with fit(X, y) and predict(X). Fit all learned preprocessing inside
that estimator. The CLI never fits a model or evaluates the final holdout.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "train_test.csv"
OUT = ROOT / "reports" / "validation"
CUTOFF = pd.Timestamp("2025-09-01")
WINDOWS = (("May-Jun", "2025-05-01", "2025-07-01"),
           ("Jul-Aug", "2025-07-01", "2025-09-01"))
FEATURES = [
    "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat",
    "delivery_lon", "distance", "equipment", "weight", "date", "market_index",
]
TARGET = "posted_rate"
SEED = 42


def load_development():
    """Read dates and IDs first so reserved prices never enter this module."""
    schedule = pd.read_csv(SOURCE, usecols=["date", "load_id"])
    dates = pd.to_datetime(schedule.date, format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or not dates.between("2025-01-01", "2025-10-31").all():
        raise ValueError("Expected January-October 2025 dates.")
    if schedule.load_id.isna().any() or not schedule.load_id.is_unique:
        raise ValueError("Invalid or duplicate load IDs.")
    reserved = dates >= CUTOFF
    if reserved.sum() != 9523 or len(schedule) != 48000:
        raise ValueError("Unexpected dataset size or holdout boundary.")
    dev = pd.read_csv(SOURCE, skiprows=np.flatnonzero(reserved) + 1,
                      usecols=["load_id", TARGET] + FEATURES, parse_dates=["date"])
    if set(dev.load_id) != set(schedule.loc[~reserved, "load_id"]) or not dev.date.lt(CUTOFF).all():
        raise ValueError("Development IDs or dates do not match the schedule.")
    if not np.isfinite(dev[TARGET]).all() or dev[TARGET].le(0).any():
        raise ValueError("Expected positive finite development rates.")
    return dev.sort_values(["date", "load_id"]).set_index("load_id", verify_integrity=True)


def temporal_splits(dev):
    """Use a fixed two-month forecast horizon and an expanding history."""
    for name, start, end in WINDOWS:
        past = dev.loc[dev.date < start]
        future = dev.loc[(dev.date >= start) & (dev.date < end)]
        if past.empty or future.empty or past.date.max() >= future.date.min():
            raise ValueError(f"Invalid timeline in {name}")
        if future.date.max() >= CUTOFF or not past.index.intersection(future.index).empty:
            raise ValueError(f"Overlapping or reserved loads in {name}")
        yield name, past, future


def city_splits(past, future):
    """Remove all training routes touching four cities, then test one new endpoint."""
    cities = sorted(set(past.pickup) | set(past.delivery))
    groups = np.random.default_rng(SEED).permutation(cities)[:12].reshape(3, 4)
    for number, hidden in enumerate(groups, start=1):
        keep = ~(past.pickup.isin(hidden) | past.delivery.isin(hidden))
        train = past.loc[keep]
        remaining = set(train.pickup) | set(train.delivery)
        if remaining != set(cities) - set(hidden):
            raise ValueError("Removing routes also removed an unintended city.")
        one_new = future.pickup.isin(hidden) ^ future.delivery.isin(hidden)
        one_known = future.pickup.isin(remaining) | future.delivery.isin(remaining)
        test = future.loc[one_new & one_known]
        if test.empty:
            raise ValueError("No eligible unseen-city loads.")
        yield f"cities_{number}", train, test, sorted(hidden)


def input_issues(frame):
    weight_issue = frame.weight.isna() | frame.weight.le(0)
    return weight_issue | frame.market_index.isna()


def stress_inputs(future):
    """Preserve existing problems and corrupt a seeded sample of clean rows.

    Counts come from the input-only audit of 12,000 submission loads. They
    calibrate this sensitivity test only. We approximate the marginal rates
    and overlap, without assuming we know the mechanism behind the issues.
    """
    def additional(count, existing):
        return max(0, round(len(future) * count / 12000) - int(existing.sum()))

    bad_weight = future.weight.isna() | future.weight.le(0)
    missing_market = future.market_index.isna()
    blanks = additional(165, future.weight.isna())
    negative = additional(145, future.weight.lt(0))
    market = additional(249, missing_market)
    overlap = min(additional(5, bad_weight & missing_market), blanks + negative, market)
    eligible = future.index[~input_issues(future)]
    rng = np.random.default_rng(SEED + int(future.date.min().month))
    ids = rng.permutation(eligible.to_numpy())
    weight_count = blanks + negative
    market_start = weight_count - overlap
    if market_start + market > len(ids):
        raise ValueError("Too few clean rows to construct the stress test.")
    stressed = future.copy()
    stressed.loc[ids[:blanks], "weight"] = np.nan
    flip = ids[blanks:weight_count]
    stressed.loc[flip, "weight"] *= -1
    stressed.loc[ids[market_start:market_start + market], "market_index"] = np.nan
    return stressed


def metrics(actual, predicted):
    """Compute dollar errors, percentage errors and R-squared on every row."""
    y = np.asarray(actual, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    if y.ndim != 1 or not y.size or y.shape != pred.shape:
        raise ValueError("Expected one prediction per load.")
    if not np.isfinite(y).all() or not np.isfinite(pred).all() or min(y.min(), pred.min()) <= 0:
        raise ValueError("Rates and predictions must be positive and finite.")
    err = pred - y
    absolute = np.abs(err)
    variation = np.sum((y - y.mean()) ** 2)
    return {
        "loads": y.size, "mae": absolute.mean(), "rmse": np.sqrt(np.mean(err ** 2)),
        "median_ae": np.median(absolute), "mape_pct": 100 * np.mean(absolute / y),
        "wape_pct": 100 * absolute.sum() / y.sum(), "bias": err.mean(),
        "r2": 1 - np.sum(err ** 2) / variation if variation > 0 else np.nan,
    }


def fit_model(make_model, past):
    model = make_model()
    model.fit(past[FEATURES].reset_index(drop=True), past[TARGET].reset_index(drop=True))
    return model


def predict(model, future):
    # A model sees only the allowed columns, with a fresh positional index.
    x = future[FEATURES].reset_index(drop=True)
    prediction = model.predict(x)
    if isinstance(prediction, pd.Series) and not prediction.index.equals(x.index):
        raise ValueError("The estimator returned a misaligned prediction series.")
    values = np.asarray(prediction, dtype=float)
    if values.shape != (len(future),):
        raise ValueError("The estimator must return one value per row in input order.")
    return pd.Series(values, index=future.index, name="prediction")


def evaluation_rows(past, future, predictions, name):
    """Keep a private, ID-indexed record of the primary out-of-fold predictions."""
    routes = pd.MultiIndex.from_frame(past[["pickup", "delivery"]])
    seen = pd.MultiIndex.from_frame(future[["pickup", "delivery"]]).isin(routes)
    return pd.DataFrame({
        "fold": name, "actual": future[TARGET], "prediction": predictions,
        "month": future.date.dt.strftime("%Y-%m"), "equipment": future.equipment,
        "route": np.where(seen, "seen", "unseen"),
        "input_quality": np.where(input_issues(future), "issue", "clean"),
        "distance_band": pd.cut(future.distance, [0, 250, 500, 1000, 1500, 2000, np.inf]),
    }, index=future.index)


def evaluate(make_model, *, stress=True):
    """Return score rows and primary predictions. Stress cases never enter pooled scores."""
    dev = load_development()
    scores, records = [], []

    def score(fold, scenario, frame, predictions, reference=None):
        if not predictions.index.equals(frame.index):
            raise ValueError("Prediction IDs do not match evaluation IDs.")
        result = metrics(frame[TARGET], predictions)
        if reference is not None:
            baseline = metrics(frame[TARGET], reference.loc[frame.index])
            result["reference_mae"] = baseline["mae"]
            result["delta_mae"] = result["mae"] - baseline["mae"]
        scores.append({"fold": fold, "scenario": scenario, **result})

    for name, past, future in temporal_splits(dev):
        model = fit_model(make_model, past)
        original = predict(model, future)
        score(name, "temporal", future, original)
        records.append(evaluation_rows(past, future, original, name))
        if stress:
            damaged = stress_inputs(future)
            changed = input_issues(damaged) & ~input_issues(future)
            predictions = predict(model, damaged)
            score(name, "input_stress", damaged, predictions, original)
            score(name, "changed_only", damaged.loc[changed], predictions.loc[changed], original)
            for case, train, test, _ in city_splits(past, future):
                geo_model = fit_model(make_model, train)
                score(name, case, test, predict(geo_model, test), original)

    oof = pd.concat(records, verify_integrity=True)
    expected = dev.index[dev.date >= WINDOWS[0][1]]
    if not oof.index.equals(expected):
        raise ValueError("Incomplete or unordered out-of-fold predictions.")
    scores.append({"fold": "pooled", "scenario": "temporal", **metrics(oof.actual, oof.prediction)})
    for feature in ("month", "equipment", "route", "input_quality", "distance_band"):
        for value, rows in oof.groupby(feature, observed=True):
            scores.append({"fold": "pooled", "scenario": f"{feature}={value}",
                           **metrics(rows.actual, rows.prediction)})
    return pd.DataFrame(scores), oof


def main():
    dev = load_development()
    plan = []
    for name, past, future in temporal_splits(dev):
        damaged = stress_inputs(future)
        cases = [("temporal", past, future, []), ("input_stress", past, damaged, [])]
        cases.extend(city_splits(past, future))
        for case, train, test, hidden in cases:
            plan.append({
                "fold": name, "scenario": case, "train": len(train), "test": len(test),
                "input_issues": input_issues(test).sum(), "last_train": train.date.max().date(),
                "first_test": test.date.min().date(), "last_test": test.date.max().date(),
                "hidden_cities": " | ".join(hidden),
            })
    table = pd.DataFrame(plan)
    primary = table.loc[table.scenario == "temporal", "test"].sum()
    if primary != 19367:
        raise ValueError("Check the May-August evaluation windows.")
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "split_plan.csv", index=False)
    print(table[["fold", "scenario", "train", "test", "input_issues"]].to_string(index=False))
    print(f"Development loads: {len(dev):,}")
    print(f"Primary evaluation loads: {primary:,}")
    print("Reserved September-October loads: 9,523")
    print("Saved reports/validation/split_plan.csv")


if __name__ == "__main__":
    main()
