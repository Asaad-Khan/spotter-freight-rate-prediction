"""Step 3B. Inspect development prices relative to similar shipments.

These target-derived comparisons are descriptive only. They cannot be used
as prediction features. All records stay in the source file.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reports" / "eda"
BANDS = [0, 250, 500, 1000, 1500, 2000, np.inf]
FINE_BANDS = [0, 150, 250, 350, 500, 750, 1000, 1500, 2000, 2500, np.inf]
COLORS = {"Central": "#56788C", "Low": "#007669", "High": "#C64B1C"}


def load_development():
    columns = ["date", "distance", "equipment", "posted_rate"]
    frame = pd.read_csv(ROOT / "data" / "train_test.csv", usecols=columns)
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    dev = frame.loc[(dates >= "2025-01-01") & (dates < "2025-09-01")].copy()
    numeric = dev[["distance", "posted_rate"]]
    if dev.empty or dev.equipment.isna().any():
        raise ValueError("Check development dates and equipment.")
    if not np.isfinite(numeric).all().all() or numeric.le(0).any().any():
        raise ValueError("Distance and posted rate must be positive and finite.")
    dev["rpm"] = dev.posted_rate / dev.distance
    return dev


def peer_ratio(dev, boundaries):
    band = pd.cut(dev.distance, boundaries)
    groups = dev.groupby(["equipment", band], observed=True)["rpm"]
    return dev.rpm / groups.transform("median"), groups.size().min()


def classify(ratio):
    labels = pd.Series("Central", index=ratio.index)
    labels.loc[ratio < 0.5] = "Low"
    labels.loc[ratio > 2.0] = "High"
    return labels


def plot_rates(dev):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(left=.085, right=.98, bottom=.16, top=.75, wspace=.24)
    fig.text(.03, .92, "Freight prices across trip distances", fontsize=18,
             weight="bold", color="#183949")
    fig.text(.03, .85, "January–August 2025   /   Peers share equipment type and distance band",
             fontsize=11, color="#456073")
    for label, color in COLORS.items():
        rows = dev[dev.group == label]
        central = label == "Central"
        for ax, column in zip(axes, ["posted_rate", "ratio"]):
            ax.scatter(rows.distance, rows[column], s=4 if central else 12,
                       alpha=.12 if central else .76, color=color, linewidths=0,
                       label=f"{label} ({len(rows):,})")
    for ax in axes:
        ax.set_xlim(0, 3500)
        ax.set_xticks([0, 1000, 2000, 3000])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("Distance (miles)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6EA")
    axes[0].set_title("Posted rate", loc="left", weight="bold")
    axes[0].set_ylim(bottom=0)
    axes[0].yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    legend = axes[0].legend(loc="upper left", frameon=False, markerscale=1.7)
    for symbol in legend.legend_handles:
        symbol.set_alpha(1)
    right = axes[1]
    right.set_title("Rate per mile relative to peer median", loc="left", weight="bold")
    right.set_yscale("log", base=2)
    right.set_yticks([.25, .5, 1, 2, 4], ["0.25×", "0.5×", "1×", "2×", "4×"])
    for threshold in [.5, 2]:
        right.axhline(threshold, ls="--", lw=1, color="#344E60")
    fig.savefig(OUTPUT / "rate_outliers.png", dpi=160)
    plt.close(fig)


def main():
    dev = load_development()
    dev["ratio"], minimum = peer_ratio(dev, BANDS)
    dev["group"] = classify(dev.ratio)
    fine_ratio, fine_minimum = peer_ratio(dev, FINE_BANDS)
    changed = dev.group.ne(classify(fine_ratio)).sum()

    summary = dev.groupby("group").agg(
        loads=("posted_rate", "size"), min_ratio=("ratio", "min"),
        max_ratio=("ratio", "max"), median_rpm=("rpm", "median")
    ).reindex(["Low", "Central", "High"])
    summary["share_pct"] = 100 * summary.loads / len(dev)
    print(f"January-August 2025: {len(dev):,} loads")
    print(summary.round(3).to_string())
    print(f"Smallest peer groups: {minimum} standard, {fine_minimum} finer")
    print(f"Loads changing group with finer bands: {changed:,}")

    flagged = dev.group.ne("Central")
    lower, upper = dev.posted_rate.quantile([.01, .99])
    outside = ~dev.posted_rate.between(lower, upper)
    print(f"Peer flags: {flagged.sum():,} ({flagged.mean():.2%})")
    print(f"Total price percentiles 1 and 99: ${lower:,.2f} and ${upper:,.2f}")
    print(f"Peer flags inside that price range: {(flagged & ~outside).sum():,}")
    print(f"Central group outside that price range: {(~flagged & outside).sum():,}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT / "outlier_summary.csv", float_format="%.6f")
    plot_rates(dev)


if __name__ == "__main__":
    main()
