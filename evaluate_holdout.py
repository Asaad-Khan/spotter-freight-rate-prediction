"""Step 11. Score the frozen ensemble on September and October 2025.

Both forecasts are completed and fingerprinted before any holdout rates are
loaded. Only summary statistics and audit metadata are written to disk.
"""
import json
from hashlib import sha256
from importlib.metadata import version
from platform import python_version

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from baselines import MODELS
from boosting import THREADS
from ensemble import FROZEN, ROOT, ROUTE, frozen_model
from explore_outliers import BANDS
from features import training_mask
from holdout_plot import plot_daily
from validation import (
    CUTOFF,
    FEATURES,
    SEED,
    SOURCE,
    TARGET,
    fit_model,
    input_issues,
    load_development,
    metrics,
    predict,
)

OUTPUT = ROOT / "reports" / "holdout"
END = pd.Timestamp("2025-10-31")
# Hash of the Step 10 JSON with deterministic key order and no whitespace.
STEP10_SHA256 = "26b8d9843716750accbdd750b6950eb12af88311d4403dc542c398e98ae361ed"


def verify_frozen(path=FROZEN):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    if sha256(canonical.encode()).hexdigest() != STEP10_SHA256:
        raise ValueError("Configuration differs from the frozen Step 10 selection.")
    return config["name"]


def check_split(history, future):
    if len(history) != 38477 or len(future) != 9523:
        raise ValueError("Unexpected split size.")
    for frame, first, last in [(history, "2025-01-01", CUTOFF - pd.Timedelta(1, unit="D")),
                                (future, CUTOFF, END)]:
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError("Missing or duplicate load IDs.")
        days = pd.DatetimeIndex(frame.date.unique()).sort_values()
        if not days.equals(pd.date_range(first, last)):
            raise ValueError("Unexpected dates in the chronological split.")
    if not history.index.intersection(future.index).empty:
        raise ValueError("Overlapping load IDs.")
    if set(future.columns) != set(FEATURES):
        raise ValueError("Holdout inputs must contain only the approved features.")


def load_inputs():
    # load_development skips reserved rows when reading posted_rate.
    history = load_development()
    frame = pd.read_csv(SOURCE, usecols=["load_id", *FEATURES], parse_dates=["date"])
    future = frame.loc[frame.date >= CUTOFF].sort_values(["date", "load_id"])
    future = future.set_index("load_id", verify_integrity=True)
    check_split(history, future)
    return history, future


def forecast(history, future):
    # Fit once for both months. No update with realized September prices.
    model = fit_model(frozen_model, history)
    baseline = fit_model(MODELS["Ridge"], history)
    predictions = pd.DataFrame({"Ensemble": predict(model, future),
                                "Ridge": predict(baseline, future)})
    if not predictions.index.equals(future.index) or not predictions.index.is_unique:
        raise ValueError("Predictions do not match the evaluation IDs.")
    if not np.isfinite(predictions.to_numpy()).all() or (predictions <= 0).any().any():
        raise ValueError("Predictions must be positive and finite.")
    return predictions


def coverage(history, future):
    # The retained rows determine which routes and endpoints the ensemble knows.
    keep = training_mask(history, history[TARGET] / history.distance)
    retained = history.loc[keep]
    cities = set(retained.pickup) | set(retained.delivery)
    unknown = ~future.pickup.isin(cities) | ~future.delivery.isin(cities)
    routes = pd.MultiIndex.from_frame(future[ROUTE])
    seen = routes.isin(pd.MultiIndex.from_frame(retained[ROUTE]))
    quality = input_issues(future)
    info = {
        "history_rows": len(history), "ensemble_rows_retained": len(retained),
        "ensemble_rows_filtered": int((~keep).sum()), "holdout_rows": len(future),
        "last_fit_date": str(history.date.max().date()),
        "first_forecast_date": str(future.date.min().date()),
        "last_forecast_date": str(future.date.max().date()),
        "holdout_days": int(future.date.nunique()),
        "new_route_loads_before_filter": int((~routes.isin(pd.MultiIndex.from_frame(history[ROUTE]))).sum()),
        "loads_without_route_correction": int((~seen).sum()),
        "loads_with_new_city": int(unknown.sum()), "loads_with_input_issue": int(quality.sum()),
        "missing_weights": int(future.weight.isna().sum()),
        "nonpositive_weights": int(future.weight.le(0).sum()),
        "missing_market_index": int(future.market_index.isna().sum()),
    }
    month = future.date.dt.strftime("%Y-%m")
    groups = pd.DataFrame({
        "month": month, "equipment": future.equipment,
        "month_equipment": month + " / " + future.equipment,
        "month_quality": month + " / " + np.where(quality, "issue", "clean"),
        "distance_miles": pd.cut(future.distance, BANDS),
        "input_quality": np.where(quality, "issue", "clean"),
        "route_in_fit": np.where(seen, "seen", "unseen"),
        "city_in_fit": np.where(unknown, "new", "known"),
        "market_index": np.where(future.market_index.isna(), "missing", "observed"),
    }, index=future.index)
    return info, groups


def prepare():
    name = verify_frozen()
    history, future = load_inputs()
    info, groups = coverage(history, future)
    print(f"Frozen selection: {name}. Fitting on January-August only.", flush=True)
    predictions = forecast(history, future)
    digest = sha256(predictions.to_csv(float_format="%.8f", lineterminator="\n").encode()).hexdigest()
    modules = ["ensemble", "boosting", "features", "feature_experiments", "baselines",
               "explore_outliers", "validation"]
    hashes = {m: sha256((ROOT / f"{m}.py").read_text(encoding="utf-8-sig").encode()).hexdigest()
              for m in modules}
    packages = {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm")}
    info.update(model=name, config_sha256=STEP10_SHA256, forecasts_sha256=digest,
                baseline="Step 6 Ridge", feature_columns=FEATURES, source_sha256=hashes,
                python=python_version(), packages=packages)
    print(f"Validated {len(predictions):,} predictions per model before loading outcomes.", flush=True)
    return future.date, predictions, info, groups, future[ROUTE]


def read_outcomes(ids):
    # The only read of September-October prices occurs here, after prepare().
    rates = pd.read_csv(SOURCE, usecols=["load_id", TARGET])
    rates = rates.set_index("load_id", verify_integrity=True)[TARGET].reindex(ids)
    if not np.isfinite(rates.to_numpy()).all() or rates.le(0).any():
        raise ValueError("Holdout rates are missing, invalid or nonpositive.")
    return rates


def describe_errors(actual, predicted):
    result = metrics(actual, predicted)
    signed = np.asarray(predicted) - np.asarray(actual)
    absolute = np.abs(signed)
    relative = absolute / np.asarray(actual)
    result.update(p90_ae=np.quantile(absolute, 0.90), p95_ae=np.quantile(absolute, 0.95),
                  under_count=int((signed < 0).sum()), under_pct=100 * np.mean(signed < 0),
                  median_signed_pct=100 * np.median(signed / np.asarray(actual)),
                  within_5_pct=100 * np.mean(relative <= .05),
                  within_10_pct=100 * np.mean(relative <= .10))
    return result


def concentration(absolute):
    """The largest one percent by error magnitude, rounded up, remain in every score."""
    k = int(np.ceil(len(absolute) * .01))
    largest = np.sort(absolute)[-k:]
    total = np.sum(absolute)
    squares = np.sum(absolute ** 2)
    return dict(top_count=k, top_abs_error_share_pct=100 * largest.sum() / total if total else 0.,
                top_sq_error_share_pct=100 * np.sum(largest ** 2) / squares if squares else 0.)


def weekly_check(dates, absolute, draws=5000):
    """Resample the same calendar weeks for both models. Keep the short last block."""
    week = (dates - dates.min()).dt.days // 7
    sums = absolute.groupby(week).sum()
    counts = dates.groupby(week).size()
    prices = sums.div(counts, axis=0)
    weekly = pd.DataFrame({"first_day": dates.groupby(week).min(), "last_day": dates.groupby(week).max(),
                           "loads": counts, "ensemble_mae": prices.Ensemble,
                           "ridge_mae": prices.Ridge, "mae_saved": prices.Ridge - prices.Ensemble})
    rng = np.random.default_rng(SEED)
    take = rng.integers(0, len(counts), size=(draws, len(counts)))
    denominator = counts.to_numpy()[take].sum(axis=1)
    ranges = []
    values = sums.assign(mae_saved=sums.Ridge - sums.Ensemble)
    for label, amounts in values.items():
        simulated = amounts.to_numpy()[take].sum(axis=1) / denominator
        low, high = np.quantile(simulated, [.025, .975])
        ranges.append(dict(measure=label, dollars=amounts.sum() / counts.sum(),
                           p025=low, p975=high, blocks=len(counts), draws=draws))
    return weekly, pd.DataFrame(ranges)


def drift_checks(dates, routes, signed_pct):
    """Descriptive follow-up. No correction or model fitting takes place here."""
    by_day = signed_pct.groupby(dates)
    daily = by_day.quantile([.25, .5, .75]).unstack()
    daily.columns = ["p25", "median", "p75"]
    daily["loads"] = by_day.size()
    daily["under_pct"] = signed_pct.lt(0).groupby(dates).mean() * 100
    # Give each recurring directional route equal weight in the comparison.
    work = routes.assign(period=dates.dt.strftime("%Y-%m"), error=signed_pct)
    medians = work.groupby([*ROUTE, "period"]).error.median().unstack()
    paired = medians.reindex(columns=["2025-09", "2025-10"]).dropna()
    change = paired["2025-10"] - paired["2025-09"]
    route_summary = pd.DataFrame([{
        "routes_in_both_months": len(change),
        "lower_signed_error_in_october": int((change < 0).sum()),
        "median_change_pp": change.median(),
    }])
    return daily.rename_axis("date").reset_index(), route_summary


def score(dates, predictions, actual, groups, routes):
    if not predictions.index.is_unique or not all(
            predictions.index.equals(item.index) for item in (dates, actual, groups, routes)):
        raise ValueError("Mismatched holdout IDs or order.")
    if list(predictions.columns) != ["Ensemble", "Ridge"]:
        raise ValueError("Expected the frozen ensemble and fixed Ridge benchmark.")
    absolute = predictions.sub(actual, axis=0).abs()
    overall, slices = [], []
    for name, values in predictions.items():
        overall.append(dict(model=name, **describe_errors(actual, values),
                            **concentration(absolute[name].to_numpy())))
        for field in groups:
            for key, ids in groups.groupby(field, observed=True).groups.items():
                if len(ids):
                    slices.append(dict(model=name, segment=field, value=str(key),
                                       **describe_errors(actual.loc[ids], values.loc[ids])))
    weekly, ranges = weekly_check(dates, absolute)
    daily, paired_routes = drift_checks(dates, routes, (predictions.Ensemble / actual - 1) * 100)
    return {"holdout_summary": pd.DataFrame(overall), "holdout_segments": pd.DataFrame(slices),
            "holdout_daily": daily, "holdout_route_check": paired_routes,
            "holdout_weekly": weekly, "holdout_resampling": ranges}


def main():
    dates, predictions, audit, groups, routes = prepare()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "holdout_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    actual = read_outcomes(predictions.index)
    tables = score(dates, predictions, actual, groups, routes)
    for name, table in tables.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False, float_format="%.6f")
    plot_daily(tables["holdout_daily"], OUTPUT / "holdout_drift.png")

    summary = tables["holdout_summary"].set_index("model")
    columns = ["loads", "mae", "median_ae", "rmse", "mape_pct", "wape_pct", "bias", "r2"]
    print("\nSeptember-October holdout, every load included")
    print(summary[columns].round(3).to_string())
    slices = tables["holdout_segments"]
    months = slices.loc[(slices.model == "Ensemble") & (slices.segment == "month")]
    print("\nMonthly ensemble results")
    print(months.set_index("value")[columns + ["under_pct", "median_signed_pct"]].round(3).to_string())
    print("\nPaired week resampling, dollars")
    print(tables["holdout_resampling"].round(3).to_string(index=False))
    print(f"Saved aggregate results in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    with threadpool_limits(limits=THREADS):
        main()
