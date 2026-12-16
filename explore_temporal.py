"""Step 3D. Calendar patterns in January-August 2025 development data.

The peer medians use all eight months for descriptive analysis only.
Never use these summaries as model inputs or as validation scores.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from explore_outliers import BANDS, FINE_BANDS, classify, peer_ratio

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reports" / "eda"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_development():
    columns = ["date", "equipment", "distance", "posted_rate", "market_index"]
    frame = pd.read_csv(ROOT / "data" / "train_test.csv", usecols=columns)
    dates = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
    dev = frame.loc[(dates >= "2025-01-01") & (dates < "2025-09-01")].copy()
    dev["date"] = dates.loc[dev.index]
    dev["rpm"] = dev.posted_rate / dev.distance
    ratio, _ = peer_ratio(dev, BANDS)
    dev["relative_pct"] = 100 * (ratio - 1)
    dev["central"] = classify(ratio).eq("Central")
    return dev


def summarize(dev, key):
    return dev.groupby(key).agg(
        loads=("date", "size"),
        median_rpm=("rpm", "median"),
        relative_pct=("relative_pct", "median"),
        median_market=("market_index", "median"),
        market_observations=("market_index", "count"),
    )


def complete_weeks(series):
    """One observation per weekday, with incomplete Monday-Sunday weeks removed."""
    weeks = series.index.to_period("W-SUN")
    table = series.groupby([weeks, series.index.dayofweek]).median().unstack()
    table = table.reindex(columns=range(7)).dropna()
    table.columns = DAYS
    table.index.name = "week"
    return table


def weekday_check(dev, daily):
    fine_ratio, _ = peer_ratio(dev, FINE_BANDS)
    central = dev.loc[dev.central]
    checks = {
        "Six distance bands": daily.relative_pct,
        "Ten distance bands": ((fine_ratio - 1) * 100).groupby(dev.date).median(),
        "Six bands without 3B flags": central.groupby("date").relative_pct.median(),
    }
    result = []
    for method, values in checks.items():
        weeks = complete_weeks(values)
        gap = weeks.Thu - weeks.Sun
        result.append((method, len(gap), gap.gt(0).sum(), gap.median()))
    names = ["comparison", "weeks", "thu_above_sun", "median_gap_pp"]
    return pd.DataFrame(result, columns=names).set_index("comparison")


def holiday_check(daily):
    """Compare each observed holiday with nearby dates on the same weekday."""
    holidays = USFederalHolidayCalendar().holidays(
        start=daily.index.min(), end=daily.index.max(), return_name=True
    )
    rows = []
    for date, name in holidays.items():
        neighbors = date + pd.to_timedelta([-14, -7, 7, 14], unit="D")
        reference = daily.relative_pct.reindex(neighbors).dropna()
        gap = daily.at[date, "relative_pct"] - reference.median()
        rows.append((date, name, len(reference), gap))
    columns = ["date", "holiday", "reference_days", "gap_pp"]
    return pd.DataFrame(rows, columns=columns).set_index("date")


def plot_temporal(daily, weeks):
    fig = plt.figure(figsize=(12.5, 6.1))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.65, 1], left=.075, right=.975,
                            top=.78, bottom=.17, wspace=.26, hspace=.44)
    rate = fig.add_subplot(grid[0, 0])
    market = fig.add_subplot(grid[1, 0], sharex=rate)
    weekly = fig.add_subplot(grid[:, 1])
    fig.text(.045, .915, "Freight rates and the weekly pricing pattern",
             size=19, weight="bold", color="#16344B")
    fig.text(.045, .855, "January–August 2025   /   Rates per mile are compared with the median for the same equipment and distance band.",
             size=10.8, color="#415869")

    for ax, values, title, color in [
        (rate, daily.relative_pct, "Daily median rate relative to peers", "#006D65"),
        (market, daily.median_market, "Daily median market index", "#345C96"),
    ]:
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=8)
        ax.plot(values.index, values, color=color, lw=1, alpha=.38)
        ax.plot(values.index, values.rolling(7).mean(), color=color, lw=2.2)
        ax.set_xlim(daily.index.min(), daily.index.max())
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    rate.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    rate.tick_params(labelbottom=False)
    fig.text(.075, .064, "Dark lines show trailing seven-day averages.", color="#405968", size=10)

    centered = weeks.sub(weeks.median(axis=1), axis=0)
    weekly.set_title("Weekdays relative to their own week", loc="left",
                     fontsize=12, weight="bold", pad=8)
    weekly.axhline(0, lw=1, color="#638293")
    for i, day in enumerate(DAYS):
        values = centered[day]
        weekly.scatter([i] * len(values), values, color="#48809B", s=15, alpha=.34, linewidth=0)
        weekly.hlines(values.median(), i - .3, i + .3, color="#B74716", lw=3.1)
    weekly.set_xticks(range(7), DAYS)
    weekly.set_ylabel("Difference from weekly median (percentage points)")
    fig.text(.638, .064, f"Each dot is one of {len(weeks)} weeks. Orange marks the median.",
             color="#405968", size=9.5)
    for ax in (rate, market, weekly):
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#AAC0CB")
        ax.grid(axis="y", color="#E1E9EF", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#38556A", length=0, pad=6)
    fig.savefig(OUTPUT / "temporal_patterns.png", dpi=160)
    plt.close(fig)


def main():
    dev = load_development()
    daily = summarize(dev, "date")
    if len(daily) != len(pd.date_range("2025-01-01", "2025-08-31")):
        raise ValueError("Missing development dates. Check the input before comparing weeks.")
    weeks = complete_weeks(daily.relative_pct)
    market_weeks = complete_weeks(daily.median_market)
    monthly = summarize(dev, dev.date.dt.to_period("M"))
    weekday = summarize(dev, dev.date.dt.dayofweek)
    weekday.index = pd.Index(DAYS, name="weekday")
    weekday["within_week_pp"] = weeks.sub(weeks.median(axis=1), axis=0).median()
    print(f"Development: {len(dev):,} loads, {len(daily)} dates, {len(weeks)} full weeks")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("monthly_rates", monthly), ("weekday_rates", weekday),
        ("weekday_sensitivity", weekday_check(dev, daily)),
        ("holiday_comparisons", holiday_check(daily)),
    ]:
        print(f"\n{name}\n{table.round(3).to_string()}")
        table.to_csv(OUTPUT / f"{name}.csv", float_format="%.6f")
    daily.to_csv(OUTPUT / "daily_rates.csv", float_format="%.6f")
    diff = daily[["relative_pct", "median_market"]].diff(7)
    print(f"\nThursday market index above Sunday: "
          f"{(market_weeks.Thu > market_weeks.Sun).sum()}/{len(market_weeks)} weeks")
    print(f"Daily median correlation: {daily.relative_pct.corr(daily.median_market):.3f}")
    print(f"Correlation of 7-day changes: {diff.relative_pct.corr(diff.median_market):.3f}")
    plot_temporal(daily, weeks)


if __name__ == "__main__":
    main()
