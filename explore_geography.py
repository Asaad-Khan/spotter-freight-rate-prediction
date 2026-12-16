"""Step 3C: compare route coverage and mileage, using input features only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reports" / "eda"
COLUMNS = [
    "date", "pickup", "delivery", "equipment", "distance",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
]


def city_points(frame):
    """Stack origins and destinations so each city is checked across both roles."""
    endpoints = []
    for role in ("pickup", "delivery"):
        points = frame[[role, f"{role}_lat", f"{role}_lon"]].copy()
        points.columns = ["city", "latitude", "longitude"]
        endpoints.append(points)
    return pd.concat(endpoints, ignore_index=True).drop_duplicates()


def mileage_summary(frame):
    """Haversine distance on a sphere, using the supplied coordinates."""
    lat1 = np.radians(frame.pickup_lat)
    lat2 = np.radians(frame.delivery_lat)
    delta_lon = np.radians(frame.delivery_lon - frame.pickup_lon)
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2)
    miles = 2 * 3958.76 * np.arcsin(np.sqrt(a.clip(0, 1)))
    ratio = frame.distance / miles.where(miles > 0)
    return {
        "cities": city_points(frame).city.nunique(),
        "directed_routes": len(frame.drop_duplicates(["pickup", "delivery"])),
        "zero_straight_line": miles.eq(0).sum(),
        "shorter_than_straight_line": frame.distance.lt(miles).sum(),
        "correlation": frame.distance.corr(miles),
        "median_mileage_ratio": ratio.median(),
        "ratio_over_two": ratio.gt(2).sum(),
        "max_ratio": ratio.max(),
    }


def coverage(history, future):
    """Classify every future load using only cities and routes in the past."""
    cities = set(history.pickup) | set(history.delivery)
    routes = pd.MultiIndex.from_frame(history[["pickup", "delivery"]])
    forward = pd.MultiIndex.from_frame(future[["pickup", "delivery"]]).isin(routes)
    reverse = pd.MultiIndex.from_frame(future[["delivery", "pickup"]]).isin(routes)
    new_pickup = ~future.pickup.isin(cities)
    new_delivery = ~future.delivery.isin(cities)
    known = ~(new_pickup | new_delivery)
    counts = {
        "loads": len(future),
        "seen_route": forward.sum(),
        "reverse_only": (~forward & reverse).sum(),
        "known_cities_neither_direction": (known & ~forward & ~reverse).sum(),
        "new_pickup_only": (new_pickup & ~new_delivery).sum(),
        "new_delivery_only": (new_delivery & ~new_pickup).sum(),
        "both_new": (new_pickup & new_delivery).sum(),
    }
    counts["unseen_route_pct"] = 100 * (~forward).mean()
    counts["new_city_pct"] = 100 * (~known).mean()
    return counts


def plot_coverage(summary, by_city):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=.10, right=.94, top=.72, bottom=.16, wspace=.55)
    fig.text(.035, .90, "Route coverage for future freight loads",
             size=18, weight="bold", color="#15384B")
    fig.text(.035, .82, "Each two-month period is compared with all earlier months in 2025.",
             size=11, color="#465D67")
    pct = summary.unseen_route_pct
    left.barh(summary.index, pct, height=.53, color=["#638298"] * 3 + ["#126862"])
    for i, value in enumerate(pct):
        left.text(value + .18, i, f"{value:.3f}%", va="center")
    left.set_xlim(0, max(pct.max() * 1.23, 1))
    left.invert_yaxis()
    left.set_title("Loads on unseen directional routes", loc="left", weight="bold", pad=12)
    left.set_xlabel("Share of loads (%)")

    right.set_title("New cities in November–December", loc="left", weight="bold", pad=12)
    right.barh(by_city.index, by_city.pickup, color="#126862", label="Pickup")
    right.barh(by_city.index, by_city.delivery, left=by_city.pickup,
               color="#9CCFC2", label="Delivery")
    for i, value in enumerate(by_city.total):
        right.text(value + 3, i, str(value), va="center")
    right.set_xlim(0, max(by_city.total.max() * 1.17, 1) if len(by_city) else 1)
    right.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.06))
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)
    fig.savefig(OUTPUT / "route_coverage.png", dpi=160)
    plt.close(fig)


def main():
    train, submission = [
        pd.read_csv(ROOT / "data" / name, usecols=COLUMNS, parse_dates=["date"])
        for name in ("train_test.csv", "validation.csv")
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    points = city_points(pd.concat([train, submission], ignore_index=True))
    invalid = ~(points.latitude.between(-90, 90) & points.longitude.between(-180, 180))
    print(f"Invalid coordinate pairs: {invalid.sum()}")
    print(f"Cities with multiple coordinate pairs: {points.city.value_counts().gt(1).sum()}")
    geo = pd.DataFrame({"train": mileage_summary(train), "submission": mileage_summary(submission)})
    print(geo.round(5).to_string())
    geo.to_csv(OUTPUT / "mileage_summary.csv")

    windows = {}
    for label, month in [("May-Jun", 5), ("Jul-Aug", 7), ("Sep-Oct", 9)]:
        start = pd.Timestamp(2025, month, 1)
        end = start + pd.DateOffset(months=2)
        windows[label] = coverage(train[train.date < start],
                                  train[(train.date >= start) & (train.date < end)])
    windows["Nov-Dec"] = coverage(train, submission)
    summary = pd.DataFrame(windows).T
    print("\nRoute coverage by period")
    print(summary.T.to_string(float_format=lambda value: f"{value:,.3f}".rstrip("0").rstrip(".")))
    summary.to_csv(OUTPUT / "route_coverage.csv", index_label="period")

    known = set(train.pickup) | set(train.delivery)
    by_city = pd.DataFrame({
        role: submission.loc[~submission[role].isin(known), role].value_counts()
        for role in ("pickup", "delivery")
    }).fillna(0).astype(int)
    by_city["total"] = by_city.pickup + by_city.delivery
    by_city = by_city.sort_values("total")
    print("\nNew cities by endpoint")
    print(by_city.to_string())
    by_city.to_csv(OUTPUT / "new_cities.csv", index_label="city")
    plot_coverage(summary, by_city)

    lane = train[(train.pickup == "Lexington") & (train.delivery == "Fort Wayne")]
    dry_van = lane.loc[lane.equipment == "Dry Van", "distance"]
    print(f"Lexington to Fort Wayne: {len(lane)} loads, {len(dry_van)} Dry Van")
    print(f"Dry Van mileage range: {dry_van.min():.1f} to {dry_van.max():.1f}")


if __name__ == "__main__":
    main()
