"""CPU boosting candidates for the fixed, two-month freight validation windows."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from feature_experiments import SHORTLIST
from features import FeatureRidge, build_features, training_mask
from validation import SEED

THREADS = 4
ENGINES = ("CatBoost", "LightGBM", "XGBoost", "HistGB")


@dataclass(frozen=True)
class Recipe:
    compact: bool = False
    absolute: bool = False
    filter_train: bool = True
    residual: bool = False
    native: bool = False


# Five common recipes and one CatBoost-specific categorical comparison.
RECIPES = {
    "full_squared": Recipe(),
    "full_absolute": Recipe(absolute=True),
    "all_rows_absolute": Recipe(absolute=True, filter_train=False),
    "compact_squared": Recipe(compact=True),
    "ridge_residual": Recipe(compact=True, residual=True),
    "native_squared": Recipe(native=True),
}


def reference_model(alpha=100.0):
    return FeatureRidge(SHORTLIST, log_target=True, filter_train=True, alpha=alpha)


def make_candidate(config):
    """Rebuild a saved Step 9 candidate without running or importing Optuna."""
    if config["engine"] == "Ridge":
        return reference_model(alpha=config["ridge_alpha"])
    return FreightBooster(**config)


def make_booster(engine, absolute):
    """Fixed starting settings. No model receives a validation target or stops on it."""
    rounds = 300
    rate = 0.06
    if engine == "CatBoost":
        return CatBoostRegressor(
            iterations=rounds, learning_rate=rate, depth=6,
            loss_function="MAE" if absolute else "RMSE",
            random_seed=SEED, thread_count=THREADS, verbose=False, allow_writing_files=False,
        )
    if engine == "LightGBM":
        return LGBMRegressor(
            n_estimators=rounds, learning_rate=rate, num_leaves=31,
            objective="regression_l1" if absolute else "regression_l2",
            random_state=SEED, n_jobs=THREADS, verbosity=-1,
            deterministic=True, force_col_wise=True,
        )
    if engine == "XGBoost":
        return XGBRegressor(
            n_estimators=rounds, learning_rate=rate, max_depth=6, tree_method="hist",
            objective="reg:absoluteerror" if absolute else "reg:squarederror",
            random_state=SEED, n_jobs=THREADS,
        )
    if engine == "HistGB":
        return HistGradientBoostingRegressor(
            max_iter=rounds, learning_rate=rate, max_leaf_nodes=31,
            loss="absolute_error" if absolute else "squared_error",
            early_stopping=False, random_state=SEED,
        )
    raise ValueError(f"Unknown boosting engine: {engine}")


def tree_features(x, compact):
    if not compact:
        return build_features(x, SHORTLIST)
    # Keep raw endpoints and the calendar terms, omitting city indicators
    # and the polynomial and piecewise expansions used by Ridge.
    frame = build_features(x, ("repair_sign", "quarter_end", "year_cycle"))
    for name in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        frame[name] = x[name]
    return frame


def encoder_for(frame, native):
    categories = [c for c in ("equipment", "pickup", "delivery") if c in frame]
    numeric = [c for c in frame if c not in categories]
    if native:
        return ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("category", "passthrough", categories),
        ], verbose_feature_names_out=False).set_output(transform="pandas")
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])


class FreightBooster:
    """Fit either direct trees or an additive correction to the Step 7 Ridge model."""

    def __init__(self, engine, recipe, *, ridge_alpha=100.0, residual_scale=1.0,
                 tree_params=None):
        self.engine = engine
        self.recipe = RECIPES[recipe]
        self.ridge_alpha = ridge_alpha
        self.residual_scale = residual_scale
        self.tree_params = dict(tree_params or {})
        if not self.recipe.residual and (ridge_alpha != 100.0 or residual_scale != 1.0):
            raise ValueError("Ridge and correction settings require a residual model.")
        if self.recipe.native and engine != "CatBoost":
            raise ValueError("The native categorical comparison requires CatBoost.")

    def _matrix(self, frame):
        values = self.encoder.transform(frame)
        if self.recipe.native:
            return values
        # Uniform numerical input for the four engines, including unknown cities.
        values = values.astype(np.float32, copy=False)
        return pd.DataFrame(values).add_prefix("f")

    def fit(self, x, y):
        rpm = y / x.distance
        keep = training_mask(x, rpm) if self.recipe.filter_train else np.ones(len(x), dtype=bool)
        train = x.loc[keep]
        target = np.log(rpm.loc[keep].to_numpy())
        if self.recipe.residual:
            # Additive fit: the initial function is fitted on this history only.
            # Its own training residuals are the second stage's response.
            self.base = reference_model(self.ridge_alpha).fit(x, y)
            target -= np.log(self.base.predict(train) / train.distance.to_numpy())
        frame = tree_features(train, self.recipe.compact)
        self.encoder = encoder_for(frame, self.recipe.native).fit(frame)
        self.booster = make_booster(self.engine, self.recipe.absolute)
        self.booster.set_params(**self.tree_params)
        options = {"cat_features": ["equipment", "pickup", "delivery"]} if self.recipe.native else {}
        self.booster.fit(self._matrix(frame), target, **options)
        return self

    def predict(self, x):
        frame = tree_features(x, self.recipe.compact)
        log_prediction = self.booster.predict(self._matrix(frame))
        if self.recipe.residual:
            return self.base.predict(x) * np.exp(self.residual_scale * log_prediction)
        return x.distance.to_numpy() * np.exp(log_prediction)
