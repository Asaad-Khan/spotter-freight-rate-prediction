"""Reproduce Step 7 comparisons. Run from the project root with Python."""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import MODELS
from features import FeatureRidge, GROUPS, training_mask
from validation import evaluate, load_development, temporal_splits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "features"
SHORTLIST = tuple(g for g in GROUPS if g not in {
    "equipment_distance", "missing_flags", "weekday"
})


def experiments():
    # Replay Step 6 and verify that the new estimator reproduces it with no groups.
    yield "Step 6 Ridge", MODELS["Ridge"], True
    yield "Parity check", FeatureRidge, False
    for group in GROUPS:
        yield "Add " + group, partial(FeatureRidge, [group]), False

    # A 2 x 2 comparison with the same features. Only the training labels
    # participate in filtering. Validation always uses every scheduled load.
    yield "All features", partial(FeatureRidge, GROUPS), False
    yield "All + log", partial(FeatureRidge, GROUPS, log_target=True), False
    yield "All + filter", partial(FeatureRidge, GROUPS, filter_train=True), False
    robust = partial(FeatureRidge, log_target=True, filter_train=True)
    yield "All + log + filter", partial(robust, GROUPS), True
    for group in GROUPS:
        reduced = [g for g in GROUPS if g != group]
        yield "Remove " + group, partial(robust, reduced), group == "cities"

    # Check the combined influence of both long-horizon calendar terms.
    no_cycle = [g for g in GROUPS if g not in {"year_cycle", "quarter_end"}]
    yield "Without annual and quarter terms", partial(robust, no_cycle), False
    yield "Reduced Ridge", partial(robust, SHORTLIST), True


def check_reference(oof, scores):
    """Reconcile the run with both the project benchmark and the local Step 6 file."""
    row = scores.loc[(scores.fold == "pooled") & (scores.scenario == "temporal")].iloc[0]
    if len(oof) != 19367 or not np.isclose(row.mae, 123.597798, atol=.01, rtol=0):
        raise ValueError("Step 6 benchmark mismatch. Check validation.py and baselines.py.")
    previous = ROOT / "reports" / "baselines" / "baseline_summary.csv"
    if previous.exists():
        saved = pd.read_csv(previous, index_col="model").loc["Ridge"]
        for metric in ("mae", "median_ae", "rmse"):
            if not np.isclose(row[metric], saved[metric], atol=.01, rtol=0):
                raise ValueError(f"Local Step 6 {metric} differs. Rerun baselines.py.")
        print("Local Step 6 scores verified.")
    else:
        print("Step 6 benchmark reproduced. Local baseline_summary.csv unavailable.")


def summarize(scores):
    temporal = scores.loc[scores.scenario == "temporal"]
    summary = temporal.loc[temporal.fold == "pooled"].set_index("experiment")[
        ["loads", "mae", "rmse", "median_ae", "wape_pct", "mape_pct", "bias", "r2"]
    ].copy()
    windows = temporal.pivot(index="experiment", columns="fold", values="mae")
    summary["may_jun_mae"] = windows["May-Jun"]
    summary["jul_aug_mae"] = windows["Jul-Aug"]
    summary["mae_change_vs_step6"] = summary.mae - summary.loc["Step 6 Ridge", "mae"]
    return summary


def main():
    dev = load_development()
    for fold, past, future in temporal_splits(dev):
        keep = training_mask(past, past.posted_rate / past.distance)
        print(f"{fold} filtered variants: {keep.sum():,} training rows "
              f"({(~keep).sum()} excluded), all {len(future):,} evaluation rows")

    results = []
    reference = None
    for name, factory, stress in experiments():
        print(f"Running {name} ...", flush=True)
        scores, oof = evaluate(factory, stress=stress)
        if reference is None:
            check_reference(oof, scores)
            reference = oof
        elif not oof.actual.equals(reference.actual):
            raise ValueError(f"Evaluation IDs or labels differ for {name}.")
        if name == "Parity check":
            np.testing.assert_allclose(oof.prediction, reference.prediction, rtol=1e-7, atol=1e-6)
            continue
        scores.insert(0, "experiment", name)
        scores["stress_run"] = stress
        results.append(scores)

    scores = pd.concat(results, ignore_index=True)
    summary = summarize(scores)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "feature_summary.csv", float_format="%.6f")
    scores.to_csv(OUT / "feature_scores.csv", index=False, float_format="%.6f")
    print("\nAll windows use the same evaluation loads. Errors are in dollars.")
    print(summary[["may_jun_mae", "jul_aug_mae", "mae", "median_ae", "rmse"]].round(2).to_string())
    comparison = summary.loc["Reduced Ridge", "mae"] / summary.loc["Step 6 Ridge", "mae"]
    print(f"\nReduced Ridge MAE improvement over Step 6: {1 - comparison:.2%}")
    print("Saved reports/features/feature_summary.csv and feature_scores.csv")


if __name__ == "__main__":
    main()
