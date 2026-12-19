"""Plot aggregate holdout diagnostics without exporting individual load rates."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


def plot_daily(daily, path):
    """Show location and spread of daily signed percentage errors."""
    data = daily.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(data.date)
    start, end = dates.iloc[0], dates.iloc[-1]
    ink, muted, teal, band = "#123042", "#486271", "#026863", "#CDE7E3"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig = plt.figure(figsize=(11.2, 5.5), dpi=165, facecolor="white")
        ax = fig.add_axes([.078, .188, .845, .535])
        fig.text(.039, .925, "FREIGHT RATE PREDICTION    /    SEPTEMBER–OCTOBER 2025",
                 color=teal, size=9.6, weight="bold")
        fig.text(.038, .842, "Daily pricing error on the holdout", color=ink, weight="bold", size=20)
        fig.text(.039, .783, f"{data.loads.sum():,} loads  ·  Negative values indicate predictions "
                 "below posted rates.", size=11, color=muted)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2EBED", linewidth=.85)
        ax.fill_between(dates, data.p25.to_numpy(), data.p75.to_numpy(), facecolor=band,
                        label="Middle 50% of daily errors")
        ax.axhline(0, color="#69808A", linewidth=1.1, linestyle=(0, (4, 3)))
        ax.plot(dates, data["median"], linewidth=2.5, color=teal, label="Daily median")
        ax.axvline(pd.Timestamp("2025-10-01"), color="#82989E", linewidth=.9, linestyle=(0, (2, 3)))
        last = data["median"].iloc[-1]
        ax.scatter(end, last, color=teal, s=38, zorder=4, clip_on=False, edgecolor="white")
        ax.annotate(f"{last:.2f}%", (end, last), xytext=(6, 0), textcoords="offset points",
                    va="center", color=teal, weight="bold", size=10)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlim(start, end)
        ax.set_ylim(min(-1.0, data.p25.min() - .45), max(1., data.p75.max() + .25))
        ticks = [pd.Timestamp("2025-09-01") + pd.Timedelta(i, unit="D") for i in (0, 7, 14, 21, 30, 37, 44, 51, 60)]
        ax.set_xticks(ticks, [f"{t:%b} {t.day}" for t in ticks])
        ax.tick_params(axis="both", length=0, pad=8, labelcolor=muted, labelsize=9.5)
        ax.spines[:].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], ncol=2, frameon=False, loc="lower right",
                  bbox_to_anchor=(1.02, 1.095), fontsize=9.4, labelcolor=ink, columnspacing=1.4)
        fig.text(.039, .05, "Signed error = 100 × (predicted rate − posted rate) / posted rate.  "
                 "The shaded area spans each day’s 25th to 75th percentiles.", size=9, color=muted)
        fig.savefig(path, dpi=165)
        plt.close(fig)
