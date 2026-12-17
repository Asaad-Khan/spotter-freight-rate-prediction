"""Step 8. Compare boosting strategies on the same historical loads as Step 7."""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boosting import ENGINES, RECIPES, THREADS, FreightBooster, reference_model
from validation import SEED, evaluate, load_development

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reports" / "boosting"


def verify_ridge(reference):
    """Check the local Step 7 file when available and always verify the benchmark."""
    if len(reference) != 19367 or not reference.index.is_unique:
        raise ValueError("Expected 19,367 unique evaluation loads.")
    error = reference.prediction - reference.actual
    current = np.array([error.abs().mean(), np.sqrt(error.pow(2).mean()), error.abs().median()])
    expected = np.array([87.928742, 623.872351, 23.519824])
    if not np.allclose(current, expected, atol=0.01, rtol=0):
        raise ValueError(f"Step 7 mismatch. Check the data and feature files. Got {current}")
    path = ROOT / "reports" / "features" / "feature_summary.csv"
    if path.exists():
        local = pd.read_csv(path, index_col="experiment")
        old = local.loc["Reduced Ridge", ["mae", "rmse", "median_ae"]].to_numpy(dtype=float)
        if not np.allclose(current, old, atol=0.01, rtol=0):
            raise ValueError("Local Step 7 results differ. Rerun feature_experiments.py.")
        print("Local Step 7 summary verified.")
    else:
        print("Ridge reproduced. No local Step 7 summary file found.")
    print(f"Reference: {len(reference):,} loads, Ridge MAE ${current[0]:.2f}", flush=True)


def run_candidate(engine, recipe, factory, reference, stress):
    scores, oof = evaluate(factory, stress=stress)
    if not oof.actual.equals(reference.actual):
        raise ValueError(f"Evaluation IDs or labels changed for {engine} {recipe}.")
    scores.insert(0, "recipe", recipe)
    scores.insert(0, "model", engine)
    return scores, (oof.prediction - oof.actual).abs()


def paired_differences(errors, folds, pairs=None):
    """Resample the same date blocks for all finalists, separately within each fold.

    Positive savings mean lower MAE. These are descriptive sensitivity ranges
    conditional on the fitted models and the two development windows.
    """
    dates = load_development().loc[errors.index, "date"]
    rng = np.random.default_rng(SEED)
    draws = 5000
    totals = np.zeros((draws, len(errors.columns)))
    counts = np.zeros(draws)
    for _, part in errors.groupby(folds, sort=False):
        days = dates.loc[part.index]
        # Keep the shorter final block to include every evaluation load.
        blocks = part.groupby((days - days.min()).dt.days // 7)
        sums = blocks.sum().to_numpy()
        sizes = blocks.size().to_numpy()
        sample = rng.integers(len(sizes), size=(draws, len(sizes)))
        totals += sums[sample].sum(axis=1)
        counts += sizes[sample].sum(axis=1)
    sampled = pd.DataFrame(totals / counts[:, None], columns=errors.columns)
    mae = errors.mean()
    if pairs is None:
        leaders = mae.drop("Ridge").sort_values().index
        pairs = [(name, "Ridge") for name in leaders] + [(leaders[0], leaders[1])]
    rows = []
    for candidate, baseline in pairs:
        lower, upper = np.quantile(sampled[baseline] - sampled[candidate], [.025, .975])
        rows.append((candidate, baseline, mae[baseline] - mae[candidate], lower, upper))
    return pd.DataFrame(rows, columns=["model", "reference", "mae_saved", "p025", "p975"])


def main():
    print("Checking the Step 7 reference ...", flush=True)
    ridge_scores, reference = evaluate(reference_model, stress=True)
    verify_ridge(reference)
    ridge_scores.insert(0, "recipe", "step7")
    ridge_scores.insert(0, "model", "Ridge")
    runs = [ridge_scores]
    errors = pd.DataFrame({"Ridge": (reference.prediction - reference.actual).abs()})

    # Screen on the two fixed chronological folds, then repeat the lowest-MAE
    # configuration per engine on the geographic and damaged-input scenarios.
    for engine in ENGINES:
        candidates = {}
        for name, recipe in RECIPES.items():
            if recipe.native and engine != "CatBoost":
                continue
            factory = partial(FreightBooster, engine, name)
            print(f"{engine:10s} {name:20s}", end=" ", flush=True)
            scores, losses = run_candidate(engine, name, factory, reference, stress=False)
            mae = scores.loc[(scores.fold == "pooled") & (scores.scenario == "temporal"), "mae"].item()
            candidates[name] = (mae, scores, losses)
            print(f"MAE ${mae:.2f}", flush=True)

        best = min(candidates, key=lambda key: candidates[key][0])
        print(f"Stress checks for {engine} {best} ...", flush=True)
        factory = partial(FreightBooster, engine, best)
        repeated, losses = run_candidate(engine, best, factory, reference, stress=True)
        if not np.allclose(candidates[best][2], losses, atol=.01, rtol=1e-6):
            raise ValueError(f"Temporal errors did not repeat for {engine} {best}.")
        errors[engine] = losses
        for name, (_, scores, _) in candidates.items():
            runs.append(repeated if name == best else scores)

    full = pd.concat(runs, ignore_index=True)
    temporal = full.loc[full.scenario == "temporal"]
    keys = ["model", "recipe"]
    summary = temporal.loc[temporal.fold == "pooled"].drop(columns=[
        "scenario", "fold", "reference_mae", "delta_mae"
    ]).set_index(keys)
    windows = temporal.pivot(index=keys, columns="fold", values="mae")
    summary["may_jun_mae"] = windows["May-Jun"]
    summary["jul_aug_mae"] = windows["Jul-Aug"]
    summary["mae_change_vs_ridge"] = summary.mae - summary.at[("Ridge", "step7"), "mae"]
    for column, mask in [
        ("city_mean_delta_mae", full.scenario.str.startswith("cities_")),
        ("input_mean_delta_mae", full.scenario == "input_stress"),
        ("changed_only_mean_delta_mae", full.scenario == "changed_only"),
    ]:
        # Average paired differences equally across stress scenarios.
        summary[column] = full.loc[mask].groupby(keys).delta_mae.mean()
    summary = summary.sort_values("mae")
    paired = paired_differences(errors, reference.fold)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUTPUT / "boosting_scores.csv", index=False, float_format="%.6f")
    summary.to_csv(OUTPUT / "boosting_summary.csv", float_format="%.6f")
    paired.to_csv(OUTPUT / "paired_mae.csv", index=False, float_format="%.6f")
    print("\nLowest temporal MAE per model family, in dollars")
    cols = ["may_jun_mae", "jul_aug_mae", "mae", "median_ae", "rmse", "bias"]
    print(summary.dropna(subset=["city_mean_delta_mae"])[cols].round(2).to_string())
    print("\nPaired MAE savings and 7-day block resampling ranges, in dollars")
    print(paired.round(3).to_string(index=False))
    print("Saved boosting_summary.csv, boosting_scores.csv and paired_mae.csv in reports/boosting/")


if __name__ == "__main__":
    with threadpool_limits(limits=THREADS):
        main()
