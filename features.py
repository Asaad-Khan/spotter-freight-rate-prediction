"""Fold-local freight features and a configurable Ridge model."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baselines import regression_inputs
from explore_outliers import BANDS

# Each group can be switched off without changing the other groups.
GROUPS = (
    "distance_curve", "equipment_distance", "coordinates", "cities",
    "repair_sign", "weight_curve", "missing_flags", "market_interactions",
    "weekday", "quarter_end", "year_cycle",
)


def build_features(x, groups):
    """Row-wise transformations. No rate, quote, ID or batch statistics."""
    f = regression_inputs(x)
    log_miles = np.log(x.distance / 1000)
    if "distance_curve" in groups:
        # Continuous piecewise-linear relationship on the log mileage scale.
        for miles in BANDS[1:-1]:
            f[f"above_{miles}"] = np.log(x.distance / miles).clip(lower=0)

    if "coordinates" in groups:
        for role in ("pickup", "delivery"):
            # Fixed reference near the center of the geographic coverage.
            lat = x[role + "_lat"] - 36
            lon = x[role + "_lon"] + 95
            f[role + "_lat"] = lat
            f[role + "_lon"] = lon
            f[role + "_lat2"] = lat ** 2
            f[role + "_lon2"] = lon ** 2
            f[role + "_lat_lon"] = lat * lon
        f["lat_span"] = (x.delivery_lat - x.pickup_lat).abs()
        f["lon_span"] = (x.delivery_lon - x.pickup_lon).abs()
    if "cities" in groups:
        f[["pickup", "delivery"]] = x[["pickup", "delivery"]]

    if "repair_sign" in groups:
        f["weight"] = x.weight.abs().replace(0, np.nan)
    if "weight_curve" in groups:
        centered = (f.weight - 30000) / 10000
        f["weight_sq"] = centered ** 2
        f["weight_cube"] = centered ** 3
    if "missing_flags" in groups:
        f["weight_missing"] = x.weight.isna().astype(float)
        f["weight_negative"] = x.weight.lt(0).astype(float)
        f["market_missing"] = x.market_index.isna().astype(float)

    if "weekday" in groups:
        angle = 2 * np.pi * x.date.dt.dayofweek / 7
        f["weekday_cos"] = np.cos(angle)
        f["weekday_sin"] = np.sin(angle)
    if "year_cycle" in groups:
        days = 365 + x.date.dt.is_leap_year.astype(int)
        angle = 2 * np.pi * (x.date.dt.dayofyear - 1) / days
        f["annual_cos"] = np.cos(angle)
        f["annual_sin"] = np.sin(angle)
    if "quarter_end" in groups:
        final_month = x.date.dt.month.mod(3).eq(0)
        f["quarter_ramp"] = final_month * x.date.dt.day / x.date.dt.days_in_month
    if "market_interactions" in groups:
        f["market_distance"] = (x.market_index - 1) * log_miles

    # Dry Van is the reference category.
    for kind in ("Flatbed", "Reefer"):
        active = x.equipment.eq(kind)
        if "equipment_distance" in groups:
            f[kind + "_distance"] = active * log_miles
        if "market_interactions" in groups:
            f[kind + "_market"] = (x.market_index - 1).where(active, 0)
        if "quarter_end" in groups:
            f[kind + "_quarter"] = active * f.quarter_ramp
    return f


def training_mask(x, rpm):
    """Estimate Step 3B peer medians using just the current training fold."""
    by_peer = rpm.groupby([x.equipment, pd.cut(x.distance, BANDS)], observed=True)
    return (rpm / by_peer.transform("median")).between(0.5, 2.0)


class FeatureRidge:
    """Keep the Step 7 penalty as the default for feature comparisons."""

    def __init__(self, groups=(), *, log_target=False, filter_train=False, alpha=100.0):
        self.groups = frozenset(groups)
        unknown = self.groups.difference(GROUPS)
        if unknown:
            raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
        self.log_target = log_target
        self.filter_train = filter_train
        self.alpha = alpha

    def fit(self, x, y):
        rpm = y / x.distance
        if self.filter_train:
            keep = training_mask(x, rpm)
            x, rpm = x.loc[keep], rpm.loc[keep]
        features = build_features(x, self.groups)
        numeric = [c for c in features if c not in ("equipment", "pickup", "delivery")]
        transformations = [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("equipment", OneHotEncoder(drop="first", handle_unknown="ignore"), ["equipment"]),
        ]
        if "cities" in self.groups:
            # Unknown cities retain coordinate features and get zero city indicators.
            transformations.append(("cities", OneHotEncoder(handle_unknown="ignore"),
                                    ["pickup", "delivery"]))
        self.model = make_pipeline(
            ColumnTransformer(transformations, sparse_threshold=0),
            Ridge(alpha=self.alpha),
        )
        self.model.fit(features, np.log(rpm) if self.log_target else rpm)
        return self

    def predict(self, x):
        fitted = self.model.predict(build_features(x, self.groups))
        rates = np.exp(fitted) if self.log_target else fitted
        return rates * x.distance.to_numpy()
