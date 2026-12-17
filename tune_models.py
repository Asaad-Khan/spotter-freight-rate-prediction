"""Step 9. Tune the two residual models on the May-August development folds.

Run without arguments for the complete search. Use --replay to refit the saved
shortlist directly. Both paths evaluate all scheduled loads, including outliers.
"""
import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from boosting import THREADS, make_candidate
from compare_models import paired_differences
from validation import SEED, evaluate

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "reports" / "tuning"
SNAPSHOT = ROOT / "configs" / "step9_candidates.json"
FAMILIES = ("Ridge", "LightGBM", "HistGB")
TRIALS = 24  # Optuna trials per booster, including four fixed starting points.
TIE_DOLLARS = 0.05
BASE = dict(alpha=100.0, loss="squared", rounds=300, rate=0.06, leaves=31,
            min_leaf=20, l2=0.0, scale=1.0)


def specification(engine, p):
    """Translate shared search parameters to each library's estimator arguments."""
    spec = dict(engine=engine, ridge_alpha=p["alpha"])
    if engine == "Ridge":
        return spec
    absolute = p["loss"] == "absolute"
    if engine == "LightGBM":
        params = dict(n_estimators=p["rounds"], learning_rate=p["rate"],
                      num_leaves=p["leaves"], min_child_samples=p["min_leaf"],
                      reg_lambda=p["l2"], objective="regression_l1" if absolute else "regression_l2")
    elif engine == "HistGB":
        params = dict(max_iter=p["rounds"], learning_rate=p["rate"],
                      max_leaf_nodes=p["leaves"], min_samples_leaf=p["min_leaf"],
                      l2_regularization=p["l2"], loss="absolute_error" if absolute else "squared_error")
    else:
        raise ValueError(f"Unknown engine {engine}")
    return dict(spec, recipe="ridge_residual", residual_scale=p["scale"], tree_params=params)


def suggest(trial):
    return dict(
        alpha=trial.suggest_categorical("alpha", [0.1, 1.0, 10.0, 30.0, 100.0]),
        loss=trial.suggest_categorical("loss", ["squared", "absolute"]),
        rounds=trial.suggest_int("rounds", 60, 360, step=30),
        rate=trial.suggest_float("rate", 0.025, 0.12, log=True),
        leaves=trial.suggest_categorical("leaves", [5, 9, 15, 23, 31]),
        min_leaf=trial.suggest_categorical("min_leaf", [10, 20, 40, 80, 160]),
        l2=trial.suggest_categorical("l2", [0.0, 1.0, 5.0, 20.0]),
        scale=trial.suggest_float("scale", 0.5, 1.0, step=0.05),
    )


def boundary_checks():
    """Follow-up grid after the first search favored full-size corrections.

    Cross three Ridge penalties with two tree counts and two leaf limits.
    Two combinations are already in the starting trials. Also check the
    effect of reducing or increasing the original correction by 15%.
    """
    for alpha in (10.0, 100.0, 250.0):
        for rounds, leaves in [(300, 31), (600, 31), (300, 63), (600, 63)]:
            if (rounds, leaves) == (300, 31) and alpha != 250.0:
                continue
            yield dict(BASE, alpha=alpha, rounds=rounds, leaves=leaves)
    for scale in (0.85, 1.15):
        yield dict(BASE, scale=scale)


def read_metrics(scores):
    windows = scores.loc[scores.scenario == "temporal"].set_index("fold")
    pooled = windows.loc["pooled"]
    if pooled.loads != 19367:
        raise ValueError("Unexpected evaluation coverage.")
    return dict(may_jun_mae=windows.at["May-Jun", "mae"], jul_aug_mae=windows.at["Jul-Aug", "mae"],
                mae=pooled.mae, rmse=pooled.rmse, median_ae=pooled.median_ae,
                mape_pct=pooled.mape_pct, wape_pct=pooled.wape_pct, bias=pooled.bias)


def select(rows):
    """Keep the original setting eligible. Disallow regression in either window.

    Treat five cents per load as a practical tie. Favor fewer possible leaves
    across the ensemble, then stronger Ridge shrinkage. This is a selection
    convention, not a statistical test.
    """
    reference = rows[0]
    eligible = [r for r in rows if r["may_jun_mae"] <= reference["may_jun_mae"]
                and r["jul_aug_mae"] <= reference["jul_aug_mae"]]
    limit = min(r["mae"] for r in eligible) + TIE_DOLLARS
    return min((r for r in eligible if r["mae"] <= limit),
               key=lambda r: (r["leaf_budget"], -r["alpha"], r["mae"]))


def search(engine):
    rows = []
    configs = []

    def measure(p, phase):
        start = perf_counter()
        config = specification(engine, p)
        scores, _ = evaluate(partial(make_candidate, config), stress=False)
        record = dict(engine=engine, trial=len(rows), phase=phase, **p, **read_metrics(scores),
                      leaf_budget=p.get("rounds", 0) * p.get("leaves", 0),
                      elapsed_s=round(perf_counter() - start, 3))
        rows.append(record)
        configs.append(config)
        print(f"{engine:9s} trial {record['trial']:2d}  MAE ${record['mae']:.3f}", flush=True)
        return record["mae"]

    if engine == "Ridge":
        for alpha in (100.0, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 300.0, 1000.0):
            measure({"alpha": alpha}, "grid")
    else:
        sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        small = dict(BASE, alpha=10.0, leaves=9, rounds=120, min_leaf=40, l2=1.0, scale=0.85)
        for params in (BASE, dict(BASE, alpha=10.0), small, dict(small, loss="absolute")):
            study.enqueue_trial(params)
        study.optimize(lambda t: measure(suggest(t), "optuna"), n_trials=TRIALS, n_jobs=1)
        for params in boundary_checks():
            measure(params, "boundary")

    chosen = select(rows)
    for row in rows:
        row["selected"] = row is chosen
    print(f"{engine} selected trial {chosen['trial']}, MAE ${chosen['mae']:.3f}", flush=True)
    return rows, configs[chosen["trial"]], chosen


def verify_reference(summary):
    """Reconcile the starting models with Step 8 when a local report is available."""
    previous = ROOT / "reports" / "boosting" / "boosting_summary.csv"
    if not previous.exists():
        print("No Step 8 report found. Using fresh reference fits.")
        return
    old = pd.read_csv(previous).set_index(["model", "recipe"])
    cols = ["may_jun_mae", "jul_aug_mae", "mae"]
    for name in FAMILIES:
        recipe = "step7" if name == "Ridge" else "ridge_residual"
        before = old.loc[(name, recipe), cols].to_numpy(float)
        now = summary.loc[name + " original", cols].to_numpy(float)
        if not np.allclose(now, before, atol=0.01, rtol=0):
            raise ValueError(f"{name} reference differs from local Step 8. Got {now} vs {before}.")
    print("All three reference models match the local Step 8 report.")


def confirm(shortlist, expected):
    """Refit each finalist and baseline afresh, including all six city exclusions."""
    rows, details, errors = [], [], {}
    reference = None
    for name in FAMILIES:
        for label, spec in [("original", specification(name, BASE)), ("selected", shortlist[name])]:
            if spec["engine"] != name:
                raise ValueError(f"Inconsistent settings for {name}.")
            key = f"{name} {label}"
            print(f"Checking {key} ...", flush=True)
            scores, oof = evaluate(partial(make_candidate, spec), stress=True)
            if reference is None:
                reference = oof
            if not oof[["actual", "fold"]].equals(reference[["actual", "fold"]]):
                raise ValueError("Evaluation loads, labels or folds changed.")
            errors[key] = (oof.prediction - oof.actual).abs()
            metrics = read_metrics(scores)
            if key in expected:
                for field in ("may_jun_mae", "jul_aug_mae", "mae"):
                    if not np.isclose(metrics[field], expected[key][field], atol=1e-5, rtol=0):
                        raise ValueError(f"Repeated {field} changed for {key}.")
            cities = scores.scenario.str.startswith("cities_")
            inputs = scores.scenario == "input_stress"
            rows.append(dict(model=key, loads=len(oof), **metrics,
                             city_mean_delta_mae=scores.loc[cities, "delta_mae"].mean(),
                             input_mean_delta_mae=scores.loc[inputs, "delta_mae"].mean()))
            details.append(scores.assign(model=key))

    summary = pd.DataFrame(rows).set_index("model")
    verify_reference(summary)
    pairs = [(name + " selected", name + " original") for name in FAMILIES]
    pairs += [("HistGB selected", "LightGBM selected"), ("HistGB selected", "LightGBM original")]
    paired = paired_differences(pd.DataFrame(errors), reference.fold, pairs=pairs)
    return summary, pd.concat(details, ignore_index=True), paired


def main(replay):
    output = OUTPUT / "replay" if replay else OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    expected = {}
    if replay:
        shortlist = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    else:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        trials, shortlist = [], {}
        for engine in FAMILIES:
            rows, shortlist[engine], chosen = search(engine)
            trials.extend(rows)
            expected[engine + " original"] = rows[0]
            expected[engine + " selected"] = chosen
        pd.DataFrame(trials).to_csv(output / "tuning_trials.csv", index=False)

    summary, scores, paired = confirm(shortlist, expected)
    (output / "step9_candidates.json").write_text(
        json.dumps(shortlist, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary.to_csv(output / "tuning_summary.csv", float_format="%.6f")
    scores.to_csv(output / "tuning_scores.csv", index=False, float_format="%.6f")
    paired.to_csv(output / "tuning_paired.csv", index=False, float_format="%.6f")
    print("\nTemporal development scores in dollars")
    columns = ["may_jun_mae", "jul_aug_mae", "mae", "median_ae", "rmse"]
    print(summary[columns].round(3).to_string())
    print("\nPaired MAE savings with descriptive 7-day block resampling ranges")
    print(paired.round(3).to_string(index=False))
    print(f"Saved results in {output.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Check saved settings without a search.")
    with threadpool_limits(limits=THREADS):
        main(parser.parse_args().replay)
