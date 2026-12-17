"""Freight model components, directional route effects and fixed-weight blends."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from boosting import make_candidate
from features import build_features, training_mask

ROOT = Path(__file__).resolve().parent
STEP9 = ROOT / "configs" / "step9_candidates.json"
FROZEN = ROOT / "configs" / "step10_model.json"
ROUTE = ["pickup", "delivery"]


class MarketIndex:
    """Use only supplied, same-date covariates and training-only fallback values."""

    def fit(self, x):
        index = x.market_index
        self.median = index.median()
        if not np.isfinite(self.median):
            raise ValueError("No observed market index in the training history.")
        self.by_weekday = index.groupby(x.date.dt.dayofweek).median()
        return self

    def transform(self, x, *, peers=True):
        # For batch scoring, compute each date separately. Rows with observed
        # values never change. Predictions for missing values can depend on
        # which same-day peers are supplied, so score a full date at a time.
        index = x.market_index
        if peers:
            index = index.fillna(index.groupby(x.date).transform("mean"))
        fallback = x.date.dt.dayofweek.map(self.by_weekday)
        return x.assign(market_index=index.fillna(fallback).fillna(self.median))


class SmoothRate:
    """Additive log-rate model sharing a smooth spatial effect across endpoints."""

    def __init__(self, alpha=10.0, curve_knots=10, spatial_knots=6):
        self.alpha = alpha
        self.curve_knots = curve_knots
        self.spatial_knots = spatial_knots

    def _design(self, x, fit=False):
        f = build_features(x, ("repair_sign", "year_cycle", "quarter_end", "market_interactions"))
        curves = f[["weight", "log_distance"]]
        categories = f[["equipment"]]
        linear = f.drop(columns=["equipment", "weight", "log_distance"])
        origin = x[["pickup_lat", "pickup_lon"]].to_numpy()
        destination = x[["delivery_lat", "delivery_lon"]].to_numpy()
        if fit:
            self.curves = make_pipeline(SimpleImputer(strategy="median"),
                                        SplineTransformer(n_knots=self.curve_knots, degree=3)).fit(curves)
            self.locations = SplineTransformer(n_knots=self.spatial_knots, degree=3).fit(
                np.vstack([origin, destination]))
            self.equipment = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(categories)
        # A shared coordinate basis gives novel cities a prediction without
        # name matching. The route adjustment below remains directional.
        spatial = self.locations.transform(origin) + self.locations.transform(destination)
        return np.column_stack([linear, self.equipment.transform(categories),
                                self.curves.transform(curves), spatial])

    def fit(self, x, y):
        rpm = y / x.distance
        keep = training_mask(x, rpm)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.model.fit(self._design(x.loc[keep], fit=True), np.log(rpm.loc[keep]))
        return self

    def predict(self, x):
        return x.distance.to_numpy() * np.exp(self.model.predict(self._design(x)))


class RouteAdjustment:
    """Partial pooling of training log residuals by ordered pickup and delivery.

    The one-way random intercept method of moments estimates a shrinkage
    strength from within- and between-route variation. This is a fitted second
    stage. Its in-sample residuals are never used to report model performance.
    """

    def fit(self, x, residual):
        residual = np.asarray(residual, dtype=float)
        if residual.shape != (len(x),) or not np.isfinite(residual).all():
            raise ValueError("Expected one finite training residual per load.")
        table = x[ROUTE].assign(error=residual).groupby(ROUTE).error.agg(["size", "mean"])
        n, k = len(x), len(table)
        self.offset = table["mean"] * 0.0
        self.penalty = None
        if k <= 1 or n <= k:
            return self
        counts = table["size"].to_numpy(dtype=float)
        means = table["mean"].to_numpy()
        within_ss = residual @ residual - counts @ (means ** 2)
        within = max(0.0, within_ss / (n - k))
        between_ms = counts @ ((means - residual.mean()) ** 2) / (k - 1)
        effective_n = (n - counts @ counts / n) / (k - 1)
        between = (between_ms - within) / effective_n
        if between > 0:
            self.penalty = float(within / between)
            self.offset = table["mean"] * counts / (counts + self.penalty)
        return self

    def predict(self, x):
        keys = pd.MultiIndex.from_frame(x[ROUTE])
        return self.offset.reindex(keys, fill_value=0.0).to_numpy()


@dataclass(frozen=True)
class Plan:
    members: tuple[str, ...]
    daily: bool = False
    route: bool = False
    smooth_new_city: bool = False


def component_settings():
    step9 = json.loads(STEP9.read_text(encoding="utf-8"))
    return {
        "Hist63": step9["HistGB"], "Light63": step9["LightGBM"],
        "Ridge10": step9["Ridge"],
        "Light31": {
            "engine": "LightGBM", "recipe": "ridge_residual", "ridge_alpha": 100.0,
            "residual_scale": 1.0,
            "tree_params": {"n_estimators": 300, "learning_rate": 0.06, "num_leaves": 31,
                            "min_child_samples": 20, "reg_lambda": 0.0, "objective": "regression_l2"},
        },
        "Smooth": {"engine": "SmoothRate", "params": {"alpha": 10.0, "curve_knots": 10,
                                                      "spatial_knots": 6}},
    }


class FreightEnsemble:
    """Fit only the components needed by the requested comparisons.

    A single plan supports validation.evaluate and later inference. During
    development, several plans can share exactly the same fitted components.
    """

    def __init__(self, plans, settings):
        self.plans = plans
        self.settings = settings
        if not plans:
            raise ValueError("Provide at least one ensemble plan.")
        for plan in plans.values():
            if not plan.members or len(set(plan.members)) != len(plan.members):
                raise ValueError("Expected distinct, equally weighted members.")
            if plan.smooth_new_city and "Smooth" not in plan.members:
                raise ValueError("New-city fallback requires the Smooth member.")
            if "Smooth" in plan.members and not plan.daily:
                raise ValueError("Smooth requires market imputation.")

    def fit(self, x, y):
        self.market = MarketIndex().fit(x)
        inputs = {False: x, True: self.market.transform(x)}
        keep = training_mask(x, y / x.distance)
        self.cities = set(x.loc[keep, "pickup"]) | set(x.loc[keep, "delivery"])
        self.models, self.adjustments = {}, {}
        for plan in self.plans.values():
            train = inputs[plan.daily]
            for member in plan.members:
                key = (plan.daily, member)
                if key not in self.models:
                    spec = self.settings[member]
                    if spec["engine"] == "SmoothRate":
                        model = SmoothRate(**spec["params"])
                    else:
                        model = make_candidate(spec)
                    self.models[key] = model.fit(train, y)
                if plan.route and key not in self.adjustments:
                    # Fit on precisely the subset used for the base regression.
                    rows = train.loc[keep]
                    fitted = self.models[key].predict(rows)
                    residual = np.log(y.loc[keep].to_numpy() / fitted)
                    self.adjustments[key] = RouteAdjustment().fit(rows, residual)
        return self

    def predict_all(self, x, *, peers=True):
        inputs = {False: x, True: self.market.transform(x, peers=peers)}
        known = x.pickup.isin(self.cities) & x.delivery.isin(self.cities)
        plain, adjusted = {}, {}
        for key, model in self.models.items():
            daily, _ = key
            plain[key] = model.predict(inputs[daily])
            if key in self.adjustments:
                adjusted[key] = plain[key] * np.exp(self.adjustments[key].predict(x))
        result = {}
        for name, plan in self.plans.items():
            values = adjusted if plan.route else plain
            pred = np.mean([values[plan.daily, m] for m in plan.members], axis=0)
            if plan.smooth_new_city:
                pred = np.where(known, pred, values[plan.daily, "Smooth"])
            result[name] = pred
        return pd.DataFrame(result, index=x.index)

    def predict(self, x, *, peers=True):
        if len(self.plans) != 1:
            raise ValueError("Use predict_all for a multi-plan comparison.")
        return self.predict_all(x, peers=peers).iloc[:, 0].to_numpy()


def frozen_model(path=FROZEN):
    """Construct a fresh, unfitted estimator using the recorded selection."""
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    plan = Plan(**{**spec["plan"], "members": tuple(spec["plan"]["members"])})
    return FreightEnsemble({spec["name"]: plan}, spec["settings"])
