"""Step 10. Compare fixed blends on prior windows and export one decision.

No independent holdout or submission prices enter the search. This is a
development comparison after exploratory feature work on the same windows.
"""
import argparse
from dataclasses import asdict
from functools import partial
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boosting import THREADS
from compare_models import paired_differences
from ensemble import ROOT, FROZEN, FreightEnsemble, Plan, component_settings, frozen_model
from validation import (FEATURES, SEED, TARGET, WINDOWS, city_splits, evaluate, fit_model, input_issues,
                        load_development, metrics, stress_inputs, temporal_splits)

OUTPUT = ROOT / "reports" / "ensemble"
REFERENCE = "Hist63"
TIE_DOLLARS = 0.10
PAIR = ("Hist63", "Light63")
MIX = ("Smooth", "Light31")

PLANS = {
    "Hist63": Plan(("Hist63",)),
    "Light63": Plan(("Light63",)),
    "Light31": Plan(("Light31",)),
    "Ridge10": Plan(("Ridge10",)),
    "Tuned pair": Plan(PAIR),
    "Hist63 daily": Plan(("Hist63",), daily=True),
    "Light31 daily": Plan(("Light31",), daily=True),
    "Smooth daily": Plan(("Smooth",), daily=True),
    "Ridge10 route": Plan(("Ridge10",), daily=True, route=True),
    "Hist63 route": Plan(("Hist63",), daily=True, route=True),
    "Light63 route": Plan(("Light63",), daily=True, route=True),
    "Light31 route": Plan(("Light31",), daily=True, route=True),
    "Smooth route": Plan(("Smooth",), daily=True, route=True),
    "Tuned pair route": Plan(PAIR, daily=True, route=True),
    "Mixed route": Plan(MIX, daily=True, route=True),
    "Mixed city fallback": Plan(MIX, daily=True, route=True, smooth_new_city=True),
}


def forecast(model, frame, *, peers=True):
    """Pass only the approved covariates, then restore the original load IDs."""
    x = frame[FEATURES].reset_index(drop=True)
    result = model.predict_all(x, peers=peers)
    if not result.index.equals(x.index) or list(result) != list(model.plans):
        raise ValueError("Invalid prediction alignment.")
    if not np.isfinite(result.to_numpy()).all() or (result <= 0).any().any():
        raise ValueError("Expected finite positive rates.")
    result.index = frame.index
    return result


def run_folds(settings):
    dev = load_development()
    factory = partial(FreightEnsemble, PLANS, settings)
    records, details, penalties = [], [], []

    def score(fold, scenario, test, predictions):
        if not predictions.index.equals(test.index):
            raise ValueError("Mismatched evaluation IDs.")
        for name, values in predictions.items():
            details.append(dict(model=name, fold=fold, scenario=scenario,
                                **metrics(test[TARGET], values)))

    for fold, past, future in temporal_splits(dev):
        print(f"{fold} | temporal and input tests on {len(future):,} loads", flush=True)
        model = fit_model(factory, past)
        for (_, member), correction in model.adjustments.items():
            penalties.append(dict(fold=fold, member=member, routes=len(correction.offset),
                                  shrinkage=correction.penalty))
        normal = forecast(model, future)
        score(fold, "temporal", future, normal)
        records.append(normal.assign(fold=fold))

        # Test degraded inputs on the same loads. A change of weight sign is
        # counted as an issue even when sign repair recovers the original value.
        damaged = stress_inputs(future)
        changed = input_issues(damaged) & ~input_issues(future)
        stressed = forecast(model, damaged)
        score(fold, "input_stress", damaged, stressed)
        score(fold, "changed_only", damaged.loc[changed], stressed.loc[changed])
        missing = future.market_index.isna()
        no_peers = forecast(model, future.loc[missing], peers=False)
        score(fold, "index_missing", future.loc[missing], normal.loc[missing])
        score(fold, "index_missing_no_peers", future.loc[missing], no_peers)

        for case, train, test, hidden in city_splits(past, future):
            print(f"{fold} | {case} | {', '.join(hidden)}", flush=True)
            geo = fit_model(factory, train)
            score(fold, case, test, forecast(geo, test))

    oof = pd.concat(records, verify_integrity=True)
    expected = dev.loc[dev.date >= WINDOWS[0][1]]
    if len(oof) != 19367 or not oof.index.equals(expected.index):
        raise ValueError("Expected all 19,367 unique scheduled evaluation loads.")
    predictions = oof.drop(columns="fold")
    score("pooled", "temporal", expected, predictions)
    for label, values in [("month", expected.date.dt.strftime("%Y-%m")),
                          ("equipment", expected.equipment), ("issue", input_issues(expected))]:
        for key, rows in expected.groupby(values):
            score("pooled", f"{label}={key}", rows, predictions.loc[rows.index])
    return pd.DataFrame(details), predictions, expected[TARGET], oof.fold, pd.DataFrame(penalties)


def summarize(scores):
    time = scores.loc[scores.scenario == "temporal"]
    out = time.loc[time.fold == "pooled"].set_index("model").drop(columns=["scenario", "fold"])
    windows = time.pivot(index="model", columns="fold", values="mae")
    out["may_jun_mae"] = windows["May-Jun"]
    out["jul_aug_mae"] = windows["Jul-Aug"]
    # Give each of the six held-city experiments one vote. They are not an
    # additional set of independent loads and never enter the temporal MAE.
    cities = scores.loc[scores.scenario.str.startswith("cities_")]
    out["city_mae"] = cities.groupby("model").mae.mean()
    for scenario in ("input_stress", "changed_only", "index_missing", "index_missing_no_peers"):
        rows = scores.loc[scores.scenario == scenario]
        total = (rows.loads * rows.mae).groupby(rows.model).sum()
        out[scenario + "_mae"] = total / rows.groupby("model").loads.sum()
    out["members"] = [len(PLANS[name].members) for name in out.index]
    return out.sort_values(["mae", "city_mae"])


def select(summary):
    """Guard both windows and the two stresses before considering simplicity."""
    cols = ["may_jun_mae", "jul_aug_mae", "input_stress_mae"]
    stable = summary[cols].le(summary.loc[REFERENCE, cols]).all(axis=1)
    passed = stable & summary.city_mae.le(summary.at["Light31", "city_mae"])
    eligible = summary.loc[passed]
    if eligible.empty:
        return REFERENCE
    close = eligible.loc[eligible.mae <= eligible.mae.min() + TIE_DOLLARS]
    # Two plans with identical temporal predictions can differ for novel cities.
    return close.sort_values(["members", "mae", "city_mae"]).index[0]


def decision(name, settings):
    plan = PLANS[name]
    return {"name": name, "plan": asdict(plan),
            "settings": {key: settings[key] for key in plan.members}}


def check_replay(path, name, details, predictions):
    """Independently refit only the selected model with the Step 5 evaluator."""
    print(f"Verifying {name} using validation.evaluate ...", flush=True)
    scores, oof = evaluate(partial(frozen_model, path), stress=True)
    if not oof.index.equals(predictions.index):
        raise ValueError("Replay changed the load order.")
    np.testing.assert_allclose(oof.prediction, predictions[name], rtol=1e-7, atol=1e-5)
    check = details.loc[details.model == name].set_index(["fold", "scenario"])
    actual = scores.set_index(["fold", "scenario"])
    shared = actual.index.intersection(check.index)
    if len(shared) < 13:
        raise ValueError("Expected temporal, city and input checks in both windows.")
    np.testing.assert_allclose(actual.loc[shared, "mae"], check.loc[shared, "mae"],
                               rtol=1e-7, atol=1e-5)
    return scores


def audit_other_cities(name, settings):
    """Post-selection sensitivity test. Shares months and loads with development."""
    plans = {key: PLANS[key] for key in ("Light31", "Mixed route", name)}
    factory = partial(FreightEnsemble, plans, settings)
    rows = []
    for fold, past, future in temporal_splits(load_development()):
        used = set().union(*(set(hidden) for _, _, _, hidden in city_splits(past, future)))
        cities = set(past.pickup) | set(past.delivery)
        remaining = np.random.default_rng(SEED).permutation(sorted(cities - used))
        if len(remaining) != 52:
            raise ValueError("Check the held-city groups.")
        for i, hidden in enumerate(remaining.reshape(-1, 4), start=1):
            print(f"{fold} | additional city group {i}/13", flush=True)
            train = past.loc[~past.pickup.isin(hidden) & ~past.delivery.isin(hidden)]
            known = set(train.pickup) | set(train.delivery)
            if known != cities - set(hidden):
                raise ValueError("Unexpected loss of training cities.")
            test = future.loc[(future.pickup.isin(hidden) & future.delivery.isin(known))
                              | (future.delivery.isin(hidden) & future.pickup.isin(known))]
            predictions = forecast(fit_model(factory, train), test)
            for key, values in predictions.items():
                rows.append(dict(model=key, fold=fold, group=i, hidden=" | ".join(sorted(hidden)),
                                 **metrics(test[TARGET], values)))
    return pd.DataFrame(rows)


def check_reference(summary):
    saved = ROOT / "reports" / "tuning" / "tuning_summary.csv"
    if not saved.is_file():
        print("Local Step 9 report absent. Using newly fitted baselines.")
        return
    old = pd.read_csv(saved, index_col="model")
    names = {"Hist63": "HistGB selected", "Light63": "LightGBM selected",
             "Light31": "LightGBM original", "Ridge10": "Ridge selected"}
    cols = ["may_jun_mae", "jul_aug_mae", "mae"]
    for key, previous in names.items():
        now = summary.loc[key, cols].to_numpy(dtype=float)
        then = old.loc[previous, cols].to_numpy(dtype=float)
        if not np.allclose(now, then, rtol=0, atol=0.01):
            print(f"Check Step 9 settings for {key}. Current {now}, previous {then}.")
            return
    print("All four baselines match the local Step 9 report within one cent.")


def main(city_audit):
    settings = component_settings()
    details, predictions, actual, folds, penalties = run_folds(settings)
    errors = predictions.sub(actual, axis=0).abs()
    summary = summarize(details)
    check_reference(summary)
    name = select(summary)
    pairs = [(candidate, REFERENCE) for candidate in summary.index if candidate != REFERENCE]
    pairs.extend([("Smooth route", "Smooth daily"), ("Light31 route", "Light31 daily")])
    pairs.extend((name, other) for other in ("Smooth route", "Light31 route") if name != other)
    paired = paired_differences(errors, folds, pairs=list(dict.fromkeys(pairs)))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "selection.json"
    path.write_text(json.dumps(decision(name, settings), sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")
    checked = check_replay(path, name, details, predictions)
    for filename, table in [("ensemble_summary", summary.reset_index()),
                            ("ensemble_scores", details), ("ensemble_paired", paired),
                            ("route_shrinkage", penalties), ("selected_scores", checked)]:
        table.to_csv(OUTPUT / (filename + ".csv"), index=False, float_format="%.6f")

    cols = ["may_jun_mae", "jul_aug_mae", "mae", "median_ae", "city_mae", "input_stress_mae"]
    print("\nDevelopment MAE and median absolute error in dollars")
    print(summary[cols].round(3).to_string())
    print(f"\nSelected: {name}")
    print("Paired MAE savings and 7-day block resampling ranges, dollars")
    print(paired.loc[paired.model == name].round(3).to_string(index=False))
    print("Fresh single-model replay passed.")
    if FROZEN.is_file():
        match = json.loads(FROZEN.read_text(encoding="utf-8")) == json.loads(path.read_text(encoding="utf-8"))
        print("Matches frozen configuration:", match)
        if not match:
            print("Review differences before using the holdout. Frozen configuration unchanged.")
    if city_audit:
        audit = audit_other_cities(name, settings)
        audit.to_csv(OUTPUT / "other_cities.csv", index=False, float_format="%.6f")
        print("Additional city tests, equally weighted mean MAE in dollars")
        print(audit.groupby("model").mae.mean().round(3).to_string())
    print("Saved reports/ensemble/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city-audit", action="store_true",
                        help="Check the remaining 52 cities after model selection.")
    with threadpool_limits(limits=THREADS):
        main(parser.parse_args().city_audit)
