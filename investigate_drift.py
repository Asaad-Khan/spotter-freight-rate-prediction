"""Step 11B. Diagnose time extrapolation using January-August prices only.

The post-holdout experiments here cannot supply an independent performance
estimate. They never modify the Step 10 configuration or Step 11 results.
"""
from functools import partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boosting import THREADS
from drift_plot import plot_comparison
from ensemble import ROOT, MarketIndex, RouteAdjustment, SmoothRate, frozen_model
from evaluate_holdout import OUTPUT as HOLDOUT
from evaluate_holdout import verify_frozen
from features import build_features, training_mask
from validation import (
    CUTOFF,
    FEATURES,
    SOURCE,
    TARGET,
    fit_model,
    load_development,
    metrics,
    predict,
    stress_inputs,
    temporal_splits,
)

OUT = ROOT / "reports" / "drift"
REFERENCE = "Frozen ensemble"
CONTROL = "Annual"
# (use annual harmonics, add a linear trend, add weekday and daily market context)
RECIPES = {
    CONTROL: (True, False, False),
    "Trend": (False, True, False),
    "Annual + trend": (True, True, False),
    "Annual + context": (True, False, True),
    "Annual + trend + context": (True, True, True),
}
PRIMARY = ("May-Jun", "Jul-Aug")


def context(x, market):
    """Compute the mean from observed indices before any target-based filtering."""
    filled = market.transform(x)
    return filled.assign(daily_index=filled.groupby("date").market_index.transform("mean"))


class CalendarRate(SmoothRate):
    """Vary only calendar and market terms in the frozen smooth component."""

    def __init__(self, name, **params):
        super().__init__(**params)
        self.annual, self.trend, self.daily = RECIPES[name]

    def _design(self, x, fit=False):
        base = super()._design(x, fit=fit)
        if not self.annual:
            # Identify the two columns by name and check the parent layout.
            groups = ("repair_sign", "year_cycle", "quarter_end", "market_interactions")
            linear = build_features(x, groups).drop(columns=["equipment", "weight", "log_distance"])
            if not np.array_equal(base[:, :linear.shape[1]], linear.to_numpy()):
                raise ValueError("The SmoothRate design has changed.")
            annual = [linear.columns.get_loc(c) for c in ("annual_cos", "annual_sin")]
            base = np.delete(base, annual, axis=1)
        extras = []
        if self.trend:
            extras.append((x.date - pd.Timestamp("2025-01-01")).dt.days)
        if self.daily:
            angle = 2 * np.pi * x.date.dt.dayofweek / 7
            extras.extend([np.cos(angle), np.sin(angle), x.daily_index])
        return np.column_stack([base, *extras]) if extras else base


class CalendarModel:
    """Each experiment refits the same splines, penalty and route shrinkage."""

    def __init__(self, name):
        settings = frozen_model().settings["Smooth"]["params"]
        self.regression = CalendarRate(name, **settings)

    def fit(self, x, y):
        self.market = MarketIndex().fit(x)
        train = context(x, self.market)
        self.regression.fit(train, y)
        keep = training_mask(x, y / x.distance)
        rows = train.loc[keep]
        log_error = np.log(y.loc[keep].to_numpy() / self.regression.predict(rows))
        self.routes = RouteAdjustment().fit(rows, log_error)
        return self

    def predict(self, x):
        rate = self.regression.predict(context(x, self.market))
        return rate * np.exp(self.routes.predict(x))


def windows(dev):
    """Two primary windows plus two overlapping checks, kept separate."""
    if dev.date.isna().any() or dev.date.ge(CUTOFF).any() or not dev.index.is_unique:
        raise ValueError("Expected unique development rows before September.")
    yield from temporal_splits(dev)
    for month, name in [(4, "Apr-May"), (6, "Jun-Jul")]:
        start = pd.Timestamp(2025, month, 1)
        end = start + pd.DateOffset(months=2)
        past = dev.loc[dev.date < start]
        future = dev.loc[dev.date.between(start, end, inclusive="left")]
        if past.empty or future.empty:
            raise ValueError(f"Missing data for {name}.")
        yield name, past, future


def score(actual, forecast):
    if not actual.index.equals(forecast.index):
        raise ValueError("Mismatched prediction IDs or order.")
    result = metrics(actual, forecast)
    result["median_signed_pct"] = 100 * (forecast / actual - 1).median()
    result["under_pct"] = 100 * forecast.lt(actual).mean()
    return result


def backtest(dev):
    scores, pooled, daily = [], {}, {}
    for fold, past, future in windows(dev):
        print(f"{fold} | {len(past):,} training, {len(future):,} forecast", flush=True)
        months = future.date.dt.month
        reference = fit_model(frozen_model, past)
        inputs = future[FEATURES]
        damaged = stress_inputs(inputs) if fold in PRIMARY else None
        for name in [REFERENCE, *RECIPES]:
            model = reference if name == REFERENCE else fit_model(partial(CalendarModel, name), past)
            pred = predict(model, inputs)
            if name == CONTROL:
                # The control must reproduce the ensemble's adjusted Smooth branch.
                x = future[FEATURES].reset_index(drop=True)
                key = (True, "Smooth")
                component = reference.models[key].predict(reference.market.transform(x))
                expected = component * np.exp(reference.adjustments[key].predict(x))
                np.testing.assert_allclose(pred, expected, rtol=1e-10)
            actual = future[TARGET]
            if name == REFERENCE:
                daily[fold] = (100 * (pred / actual - 1)).groupby(future.date).median()
            row = {"window": fold, "model": name}
            for period, mask in [("full", months.notna()), ("first", months.eq(months.min())),
                                 ("second", months.eq(months.max()))]:
                scores.append({**row, "period": period, **score(actual[mask], pred[mask])})
            if fold in PRIMARY:
                stress = predict(model, damaged)
                scores.append({**row, "period": "stress", **score(actual, stress)})
                pooled.setdefault(name, []).append(pd.DataFrame(
                    {"actual": actual, "forecast": pred, "stress": stress}))
    results = []
    for name, pieces in pooled.items():
        joined = pd.concat(pieces, verify_integrity=True)
        results.append({"model": name, **score(joined.actual, joined.forecast),
                        "stress_mae": score(joined.actual, joined.stress)["mae"]})
    return pd.DataFrame(scores), pd.DataFrame(results), daily


def screen(scores, pooled):
    """A screen for further work. It cannot change the selected estimator."""
    pairs = scores.loc[scores.window.isin(PRIMARY)].set_index(["model", "period", "window"])
    result = pooled.set_index("model").copy()
    for period, key, target in [("full", "mae", "both_windows"),
                                ("second", "mae", "second_month_mae"),
                                ("second", "median_signed_pct", "second_month_bias")]:
        wide = pairs[key].unstack("window").xs(period, level="period")[list(PRIMARY)]
        if wide.isna().any().any() or set(wide.index) != set(result.index):
            raise ValueError("Incomplete comparison.")
        values = wide.abs() if key == "median_signed_pct" else wide
        base = values.loc[REFERENCE]
        result[target] = (values.lt(base) if period == "full" else values.le(base)).all(axis=1)
    result["stress_ok"] = result.stress_mae.le(result.loc[REFERENCE, "stress_mae"])
    checks = ["both_windows", "second_month_mae", "second_month_bias", "stress_ok"]
    result["passes"] = result[checks].all(axis=1)
    for field in [*checks, "passes"]:
        result[field] = result[field].astype("boolean").mask(result.index == REFERENCE)
    return result.reset_index()


def date_sensitivity(dev):
    """Hold all shipment characteristics and imputed indices fixed across dates."""
    model = fit_model(frozen_model, dev)
    basket = model.market.transform(dev[FEATURES].reset_index(drop=True))
    anchor = CUTOFF - pd.Timedelta(1, unit="D")
    baseline = model.predict(basket.assign(date=anchor))
    rows = []
    # None of these dates activates the quarter-end ramp.
    for day in pd.to_datetime(["2025-10-01", "2025-10-31"]):
        after = model.predict(basket.assign(date=day))
        change = 100 * (after / baseline - 1)
        rows.append({"anchor": anchor, "comparison": day, "loads": len(basket),
                     "p10_pct": np.quantile(change, .1), "median_pct": np.median(change),
                     "p90_pct": np.quantile(change, .9), "mean_dollar_change": (after - baseline).mean()})
    return pd.DataFrame(rows)


def largest_change(index, errors=None):
    """Select the largest adjacent-week change using the index alone."""
    if len(index) < 14 or not index.index.equals(pd.date_range(index.index.min(), index.index.max())):
        raise ValueError("Need at least 14 consecutive days.")
    if not np.isfinite(index).all():
        raise ValueError("Need an observed index on each day.")
    trailing = index.rolling(7).mean()
    before, after = trailing.shift(1), trailing.shift(-6)
    change = after - before
    day = change.abs().idxmax()
    result = {"break_date": day, "index_before": before[day], "index_after": after[day],
              "index_change": change[day]}
    if errors is not None:
        if not errors.index.equals(index.index) or not np.isfinite(errors).all():
            raise ValueError("Expected one aligned median error per day.")
        weekly = errors.rolling(7).mean()
        earlier, later = weekly.shift(1)[day], weekly.shift(-6)[day]
        result.update(error_before_pct=earlier, error_after_pct=later, error_change_pp=later - earlier)
    return result


def market_shifts(daily):
    """Post-score description. Use only existing aggregates for holdout errors."""
    observed = pd.read_csv(SOURCE, usecols=["date", "market_index"], parse_dates=["date"])
    market = observed.groupby("date").market_index.mean()
    errors = dict(daily)
    path = HOLDOUT / "holdout_daily.csv"
    if path.exists():
        table = pd.read_csv(path, usecols=["date", "median"], parse_dates=["date"])
        errors["Sep-Oct"] = table.set_index("date", verify_integrity=True)["median"].sort_index()
    else:
        print("Step 11 daily report absent. Reporting only the index change for Sep-Oct.")
    rows = []
    for label, first in [("Apr-May", 4), ("Jul-Aug", 7), ("Sep-Oct", 9)]:
        start = pd.Timestamp(2025, first, 1)
        days = pd.date_range(start, start + pd.DateOffset(months=2), inclusive="left")
        row = largest_change(market.reindex(days), errors.get(label))
        rows.append({"window": label, **row})
    return pd.DataFrame(rows)


def main():
    verify_frozen()
    dev = load_development()
    with threadpool_limits(limits=THREADS):
        scores, pooled, daily = backtest(dev)
        summary = screen(scores, pooled)
        sensitivity = date_sensitivity(dev)
    # Descriptive comparison only, after the entire screen has finished.
    shifts = market_shifts(daily)
    tables = {"drift_windows": scores, "drift_summary": summary,
              "date_sensitivity": sensitivity, "market_shifts": shifts}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")
    plot_comparison(scores, REFERENCE, PRIMARY, OUT / "drift_backtests.png")
    display = summary[["model", "mae", "stress_mae"]].copy()
    display["screen"] = summary.passes.map({True: "Pass", False: "Fail"}).fillna("Reference")
    print(display.round(3).to_string(index=False))
    print(sensitivity.round(3).to_string(index=False))
    print(shifts.round(3).to_string(index=False))
    print(f"Alternatives passing all checks: {int(summary.passes.sum())}. "
          "Step 10 configuration unchanged.")
    print(f"Wrote aggregate diagnostics to {OUT}")


if __name__ == "__main__":
    main()
