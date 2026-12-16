"""Explore load quality and development rates before fitting any models."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "reports" / "eda"
HOLDOUT_START = pd.Timestamp("2025-09-01")


def report(name, table):
    print(f"\n{name}\n{table.round(2).to_string()}")
    table.to_csv(OUTPUT / f"{name}.csv", float_format="%.5f")


def quality(frame, keys):
    groups = frame.groupby(keys)
    flags = ["missing_weight", "negative_weight", "zero_weight", "missing_market", "any_issue"]
    result = groups[flags].mean().mul(100).add_suffix("_pct")
    result.insert(0, "loads", groups.size())
    return result


def plot_quality(monthly):
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    x = np.arange(len(monthly))
    ax.bar(x - .19, monthly.missing_weight_pct + monthly.negative_weight_pct
           + monthly.zero_weight_pct, width=.38, label="Missing or nonpositive weight",
           color="#126862")
    ax.bar(x + .19, monthly.missing_market_pct, width=.38,
           label="Missing market index", color="#d57534")
    ax.axvline(9.5, color="#59687a", linestyle="--")
    ax.set_xticks(x, pd.to_datetime(monthly.index, format="%Y-%m").strftime("%b"))
    ax.set_ylabel("Share of loads (%)")
    ax.set_title("Input quality by month in 2025  |  Submission begins in November", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUTPUT / "monthly_quality.png", dpi=160)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    validation = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    features = train.drop(columns=["posted_rate", "load_id"])
    future = validation.drop(columns="load_id")
    for label, frame in [("Training", features), ("Submission", future)]:
        print(f"{label} repeated feature rows beyond first: {frame.duplicated().sum()}")
    data = pd.concat({"train": features, "submission": future}, names=["sample"])
    data = data.reset_index(level="sample").reset_index(drop=True)
    data["month"] = data.date.dt.strftime("%Y-%m")
    data["missing_weight"] = data.weight.isna()
    data["negative_weight"] = data.weight.lt(0)
    data["zero_weight"] = data.weight.eq(0)
    data["missing_market"] = data.market_index.isna()
    data["any_issue"] = data.weight.fillna(0).le(0) | data.missing_market
    monthly = quality(data, "month")
    report("monthly_quality", monthly)
    report("equipment_quality", quality(data, ["sample", "equipment"]))
    plot_quality(monthly)
    for sample, group in data.groupby("sample"):
        print(f"{sample}: {group.any_issue.sum()} loads with either issue")
        print(group.weight.abs().groupby(np.sign(group.weight)).describe().round(1))
    lanes = ["pickup", "delivery"]
    known = pd.MultiIndex.from_frame(features[lanes])
    unseen = ~pd.MultiIndex.from_frame(future[lanes]).isin(known)
    print(f"Submission loads on unseen directional routes: {unseen.sum()}")

    dev = train.loc[train.date < HOLDOUT_START].copy()
    dev["rpm"] = dev.posted_rate / dev.distance
    dev["weight_status"] = np.select(
        [dev.weight.isna(), dev.weight.lt(0), dev.weight.eq(0)],
        ["missing", "negative", "zero"], default="positive"
    )
    dev["market_missing"] = dev.market_index.isna()
    dev["miles"] = pd.cut(dev.distance, [0, 250, 500, 1000, 1500, 2000, np.inf])
    print(f"January-August development loads: {len(dev)}")
    report("development_summary", dev[["distance", "posted_rate", "rpm"]].describe(
        percentiles=[.01, .25, .5, .75, .99]))
    for key in ["weight_status", "market_missing", "equipment", "miles"]:
        summary = dev.groupby(key, observed=True).agg(
            loads=("load_id", "size"), median_miles=("distance", "median"),
            median_rate=("posted_rate", "median"), median_rpm=("rpm", "median")
        )
        report(f"development_by_{key}", summary)


if __name__ == "__main__":
    main()
