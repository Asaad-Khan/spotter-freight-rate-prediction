"""Step 6: compare seven baselines using the fixed Step 5 validation design."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from explore_outliers import BANDS
from validation import evaluate

OUTPUT = Path(__file__).resolve().parent / "reports" / "baselines"


class GlobalMedian:
    def fit(self, x, y):
        self.price = y.median()
        return self

    def predict(self, x):
        return np.full(len(x), self.price)


class MedianPerMile:
    """Use the most specific available group, backing off to broader medians."""
    def __init__(self, level):
        self.level = level

    def fit(self, x, y):
        rpm = y / x.distance
        self.overall = rpm.median()
        if self.level in ("equipment", "peer"):
            self.by_equipment = rpm.groupby(x.equipment).median()
        if self.level == "peer":
            self.by_peer = rpm.groupby(
                [x.equipment, pd.cut(x.distance, BANDS)], observed=True
            ).median()
        return self

    def predict(self, x):
        if self.level == "distance":
            return self.overall * x.distance
        rates = x.equipment.map(self.by_equipment).fillna(self.overall)
        if self.level == "peer":
            keys = pd.MultiIndex.from_arrays([x.equipment, pd.cut(x.distance, BANDS)])
            peer = pd.Series(self.by_peer.reindex(keys).to_numpy(), index=x.index)
            rates = peer.fillna(rates)
        return rates * x.distance


def regression_inputs(x):
    # Treat nonpositive weights as unknown until sign repair is tested in Step 7.
    return pd.DataFrame({
        "log_distance": np.log(x.distance),
        "weight": x.weight.where(x.weight > 0),
        "market_index": x.market_index,
        "equipment": x.equipment,
    })


class PerMileRegression:
    """Fit a fresh pipeline per split. Training loss is per mile, scoring is in dollars."""
    def __init__(self, regressor):
        numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        features = ColumnTransformer([
            ("numbers", numbers, ["log_distance", "weight", "market_index"]),
            ("equipment", OneHotEncoder(drop="first", handle_unknown="ignore"), ["equipment"]),
        ])
        self.pipeline = make_pipeline(features, regressor)

    def fit(self, x, y):
        self.pipeline.fit(regression_inputs(x), y / x.distance)
        return self

    def predict(self, x):
        return self.pipeline.predict(regression_inputs(x)) * x.distance.to_numpy()


MODELS = {
    "Global median": GlobalMedian,
    "Distance": lambda: MedianPerMile("distance"),
    "Equipment": lambda: MedianPerMile("equipment"),
    "Peer": lambda: MedianPerMile("peer"),
    "Linear": lambda: PerMileRegression(LinearRegression()),
    "Ridge": lambda: PerMileRegression(Ridge(alpha=100.0)),
    "Huber": lambda: PerMileRegression(HuberRegressor(epsilon=1.35, max_iter=500)),
}


def main():
    scores = []
    reference = None
    tail_share = {}
    for name, factory in MODELS.items():
        print(f"Evaluating {name} ...", flush=True)
        result, oof = evaluate(factory)
        if reference is None:
            reference = oof.actual
        elif not oof.actual.equals(reference):
            raise ValueError(f"{name} was evaluated on different loads.")
        # Descriptive check only. All loads stay in the evaluation.
        squared = (oof.prediction - oof.actual).pow(2)
        largest = squared.nlargest(int(np.ceil(len(oof) * .01)))
        tail_share[name] = 100 * largest.sum() / squared.sum() if squared.sum() else 0.0
        result.insert(0, "model", name)
        scores.append(result)

    full = pd.concat(scores, ignore_index=True)
    temporal = full.loc[full.scenario == "temporal"]
    summary = temporal.loc[temporal.fold == "pooled"].set_index("model")[
        ["loads", "mae", "rmse", "median_ae", "mape_pct", "wape_pct", "bias", "r2"]
    ].copy()
    folds = temporal.pivot(index="model", columns="fold", values="mae")
    summary["may_jun_mae"] = folds["May-Jun"]
    summary["jul_aug_mae"] = folds["Jul-Aug"]
    summary["top_1pct_squared_error_share_pct"] = pd.Series(tail_share)
    summary = summary.sort_values("mae")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUTPUT / "all_scores.csv", index=False, float_format="%.6f")
    summary.to_csv(OUTPUT / "baseline_summary.csv", float_format="%.6f")
    print("\nTime-based evaluation in dollars")
    print(summary[["mae", "rmse", "median_ae", "bias", "may_jun_mae", "jul_aug_mae"]].round(2).to_string())
    best = summary.index[0]
    print(f"{best} top 1% share of squared error: {tail_share[best]:.2f}%")
    print("\nSaved reports/baselines/baseline_summary.csv and all_scores.csv")


if __name__ == "__main__":
    main()
