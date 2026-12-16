"""Step 4. Check quote stability, chronological errors and input drift.

Only January-August 2025 prices enter this audit. All labeled diagnostics
include the unusual loads identified in Step 3B. Outputs are aggregates.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explore_outliers import BANDS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "eda"
FEATURES = ["distance", "weight", "market_index", "quote_signal",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
KEYS = ["equipment", "band"]


def rank_corr(left, right):
    """Spearman correlation using average ranks for ties, without SciPy."""
    return left.rank().corr(right.rank())


def monthly_quote_checks(dev):
    rows = []
    for month, group in dev.groupby("month"):
        quote = group.quote_signal
        rpm = group.rpm
        error = quote * group.distance - group.posted_rate
        combined = quote + rpm
        rows.append({
            "month": month, "loads": len(group),
            "quote_rpm_spearman": rank_corr(quote, rpm),
            "median_abs_difference_per_mile": (quote - rpm).abs().median(),
            "median_sum_per_mile": combined.median(),
            "sum_median_abs_deviation": (combined - combined.median()).abs().median(),
            "quote_mae_usd": error.abs().mean(),
            "quote_median_abs_error_usd": error.abs().median(),
            "quote_within_10_pct": 100 * error.abs().le(.1 * group.posted_rate).mean(),
        })
    return pd.DataFrame(rows).set_index("month")


def input_checks(inputs):
    rows = []
    for month, group in inputs.groupby("month"):
        by_equipment = group.groupby("equipment").quote_signal.median()
        rows.append({
            "month": month, "loads": len(group),
            "quote_distance_spearman": rank_corr(group.quote_signal, group.distance),
            "median_quote": group.quote_signal.median(),
            "quote_std": group.quote_signal.std(),
            "equipment_median_spread": by_equipment.max() - by_equipment.min(),
            "median_market_index": group.market_index.median(),
        })
    return pd.DataFrame(rows).set_index("month")


def ks_distance(left, right):
    """Largest gap between two empirical CDFs, excluding missing values."""
    a, b = np.sort(left.dropna()), np.sort(right.dropna())
    if len(a) == 0 or len(b) == 0:
        return np.nan
    grid = np.union1d(a, b)
    cdf_a = a.searchsorted(grid, side="right") / len(a)
    cdf_b = b.searchsorted(grid, side="right") / len(b)
    return np.abs(cdf_a - cdf_b).max()


def drift_table(train, submission):
    table = pd.DataFrame(index=pd.Index(FEATURES, name="feature"))
    for name, frame in [("jan_oct", train), ("nov_dec", submission)]:
        table[name + "_median"] = frame[FEATURES].median()
        table[name + "_missing_pct"] = 100 * frame[FEATURES].isna().mean()
    table["ks_distance"] = [ks_distance(train[c], submission[c]) for c in FEATURES]
    return table.sort_values("ks_distance", ascending=False)


def fold_errors(history, future):
    """Only historical rows determine the reference prices and the adjustment."""
    typical = history.groupby(KEYS, observed=True).agg(
        base=("rpm", "median"), usual_quote=("quote_signal", "median")
    )
    past = history.join(typical, on=KEYS, validate="many_to_one")
    test = future.join(typical, on=KEYS, validate="many_to_one")
    if test[["base", "usual_quote"]].isna().any().any():
        raise ValueError("A future equipment and distance group has no history.")

    # Estimate one slope in per-mile units, with no intercept after centering.
    x = past.quote_signal - past.usual_quote
    y = past.rpm - past.base
    slope = x.dot(y) / x.dot(x) if x.dot(x) > 0 else 0.0
    adjusted = test.base + slope * (test.quote_signal - test.usual_quote)
    estimates = {"peer": test.base, "adjusted": adjusted, "direct": test.quote_signal}
    errors = pd.DataFrame({"month": test.month})
    for name, estimate in estimates.items():
        errors[name] = estimate * test.distance - test.posted_rate
    return errors


def compare_quotes(dev):
    # Use the same two expanding windows as the proposed validation design.
    dev = dev.assign(band=pd.cut(dev.distance, BANDS))
    folds = []
    for start, end in [(5, 7), (7, 9)]:
        history = dev[dev.month < start]
        future = dev[(dev.month >= start) & (dev.month < end)]
        folds.append(fold_errors(history, future))
    errors = pd.concat(folds, verify_integrity=True)
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("Some loads would be excluded from evaluation.")
    results = []
    for period, group in [*errors.groupby("month"), ("Pooled", errors)]:
        row = {"period": period, "loads": len(group)}
        for name in ["peer", "adjusted", "direct"]:
            row[name + "_mae"] = group[name].abs().mean()
            row[name + "_rmse"] = np.sqrt(group[name].pow(2).mean())
        results.append(row)
    return pd.DataFrame(results).set_index("period")


def plot_quotes(dev, labeled, inputs):
    fig = plt.figure(figsize=(12, 7.3))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], top=.81, bottom=.13,
                            left=.085, right=.97, wspace=.22, hspace=.63)
    fig.text(.055, .933, "How the quote signal changes over time",
             size=19, color="#17384B", weight="bold")
    fig.text(.055, .88, "Each dot represents a load. Both axes show percentile ranks within the month.",
             size=11, color="#405869")
    colors = ["#087668", "#C45727", "#475F93"]
    for i, (month, name) in enumerate([(1, "January"), (4, "April"), (8, "August")]):
        ax = fig.add_subplot(grid[0, i])
        rows = dev.loc[dev.month == month]
        x = 100 * rows.quote_signal.rank(pct=True)
        y = 100 * rows.rpm.rank(pct=True)
        ax.scatter(x, y, s=4, linewidths=0, alpha=.22, color=colors[i])
        corr = labeled.at[month, "quote_rpm_spearman"]
        ax.set_title(f"{name}   /   ρ = {corr:+.3f}", weight="bold", loc="left", fontsize=12)
        ax.set_xlabel("Quote signal rank")
        if i == 0:
            ax.set_ylabel("Actual rate per mile rank")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])

    ax = fig.add_subplot(grid[1, :])
    ax.set_title("Input check   /   Rank correlation between quote signal and distance",
                 loc="left", pad=12, weight="bold", fontsize=12)
    ax.axvspan(8.5, 10.5, color="#EFF1F3")
    ax.axvspan(10.5, 12.5, color="#E0EBFC")
    for month, value in inputs.quote_distance_spearman.items():
        ax.vlines(month, 0, value, color="#537790", lw=2)
        ax.scatter(month, value, color="#183D58", s=32)
        ax.text(month, value + (.13 if value >= 0 else -.14), f"{value:+.2f}",
                ha="center", va="center", fontsize=9, color="#183D58")
    ax.axhline(0, lw=.85, color="#5B7483")
    ax.set_xticks(range(1, 13), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    ax.set(xlim=(.5, 12.5), ylim=(-1.04, 1.04), ylabel="Spearman ρ")
    fig.text(.084, .038, "2025     •     January–August development     /     September–October holdout inputs     /     November–December submission inputs",
             color="#405869", size=10)
    for panel in fig.axes:
        panel.spines[["top", "right"]].set_visible(False)
        panel.spines[["bottom", "left"]].set_color("#AFBFC8")
        panel.tick_params(length=0, pad=5, colors="#395364")
        panel.grid(axis="y", alpha=.22)
        panel.set_axisbelow(True)
    fig.savefig(OUT / "quote_stability.png", dpi=160)
    plt.close(fig)


def main():
    columns = ["date", "equipment"] + FEATURES
    train = pd.read_csv(ROOT / "data" / "train_test.csv", usecols=columns + ["posted_rate"],
                        parse_dates=["date"])
    submission = pd.read_csv(ROOT / "data" / "validation.csv", usecols=columns, parse_dates=["date"])
    dev = train.loc[(train.date >= "2025-01-01") & (train.date < "2025-09-01")].copy()
    dev["month"] = dev.date.dt.month
    dev["rpm"] = dev.posted_rate / dev.distance
    inputs = pd.concat([train[columns], submission], ignore_index=True)
    inputs["month"] = inputs.date.dt.month
    labeled = monthly_quote_checks(dev)
    monthly = input_checks(inputs)
    comparisons = compare_quotes(dev)
    drift = drift_table(train[columns], submission)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in [("quote_vs_rate", labeled), ("quote_inputs", monthly),
                        ("quote_comparison", comparisons), ("numeric_drift", drift)]:
        table.to_csv(OUT / f"{name}.csv", float_format="%.7f")
    print(f"Development: {len(dev):,} loads through {dev.date.max():%Y-%m-%d}")
    print("\nQuote vs actual rate per mile, January-August")
    print(labeled[["quote_rpm_spearman", "quote_mae_usd", "quote_within_10_pct"]].round(4))
    print("\nInput-only checks, January-December")
    print(monthly[["quote_distance_spearman", "median_quote", "equipment_median_spread"]].round(4))
    print("\nMean absolute error in dollars, May-August")
    print(comparisons[["loads", "peer_mae", "adjusted_mae", "direct_mae"]].round(2))
    print("\nNumeric drift, January-October vs November-December")
    print(drift[["jan_oct_median", "nov_dec_median", "ks_distance"]].round(4))
    plot_quotes(dev, labeled, monthly)


if __name__ == "__main__":
    main()
