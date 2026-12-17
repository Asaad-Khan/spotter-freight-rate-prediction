"""Fit the frozen freight ensemble once and run the supplied two-file scorer."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score
from boosting import THREADS
from ensemble import ROOT, frozen_model
from evaluate_holdout import STEP10_SHA256, verify_frozen
from features import training_mask
from predict_december import (FIELDS, RATE, TEMPLATE, VALIDATION, forecast_december,
                              load_history)
from validation import FEATURES, TARGET, fit_model, input_issues, predict

ID = "load_id"
PREDICTION_TEMPLATE = ROOT / "data" / "validation_predictions_template.csv"
PREDICTIONS = ROOT / "validation_predictions.csv"
CHART = ROOT / "scorer_results" / "candidate_december.png"
REPORTS = ROOT / "reports" / "submission"


def check_ids(ids, label):
    if ids.hasnans or not ids.is_unique or set(ids) != score.EXPECTED_IDS:
        raise ValueError(f"{label} must contain every validation ID exactly once.")


def load_inputs(source=VALIDATION, template=PREDICTION_TEMPLATE):
    # Read only approved predictors. IDs are kept exclusively for alignment.
    batch = pd.read_csv(source, usecols=[ID, *FEATURES], parse_dates=["date"])
    blanks = pd.read_csv(template)
    if list(blanks.columns) != [ID, RATE]:
        raise ValueError("The prediction template must contain load_id,predicted_rate in order.")
    order = pd.Index(blanks[ID])
    check_ids(order, "Template")
    check_ids(pd.Index(batch[ID]), "Validation inputs")
    days = pd.DatetimeIndex(batch.date.unique()).sort_values()
    if not days.equals(pd.date_range("2025-11-01", "2025-12-31")):
        raise ValueError("Expected the November-December 2025 validation period.")
    required = batch[FEATURES].drop(columns=["weight", "market_index"])
    if required.isna().any().any() or batch.distance.le(0).any():
        raise ValueError("Missing required inputs or invalid mileage.")
    if np.isinf(batch.select_dtypes(include="number").to_numpy()).any():
        raise ValueError("Infinite validation input.")
    if batch.market_index.dropna().le(0).any():
        raise ValueError("Observed market indices must be positive.")
    # Stable batch order makes the daily aggregation independent of CSV order.
    batch = batch.sort_values(["date", ID]).set_index(ID)
    return batch[FEATURES], order


def align_predictions(rates, order):
    check_ids(rates.index, "Predictions")
    check_ids(order, "Template")
    result = pd.DataFrame({ID: order, RATE: rates.reindex(order).round(2).to_numpy()})
    score.validate_predictions(result)
    # The scorer checks membership. Also check each value against the model
    # in its own original order, independently of the template order.
    keyed = result.set_index(ID)[RATE]
    pd.testing.assert_index_equal(keyed.index, order, check_names=False)
    np.testing.assert_array_equal(keyed.loc[rates.index], rates.round(2))
    return result


def install(staged, target, backups):
    """Preserve any earlier, different file before replacing it on the same volume."""
    if target.exists():
        original = target.read_bytes()
        if original == staged.read_bytes():
            return
        backups.mkdir(parents=True, exist_ok=True)
        copy = backups / f"{target.stem}-{sha256(original).hexdigest()[:16]}.csv"
        if not copy.exists():
            shutil.copyfile(target, copy)
    staged.replace(target)


def save_pair(predictions, december, template, root=ROOT):
    """Validate both round trips before changing either requested path."""
    with TemporaryDirectory(dir=root) as directory:
        first = Path(directory) / PREDICTIONS.name
        second = Path(directory) / TEMPLATE.name
        for frame, path in [(predictions, first), (december, second)]:
            frame.to_csv(path, index=False, float_format="%.2f", lineterminator="\n")
        saved, fixed = pd.read_csv(first), pd.read_csv(second)
        score.validate_predictions(saved)
        score.validate_december(fixed)
        pd.testing.assert_frame_equal(saved, predictions, check_exact=True, check_dtype=False)
        pd.testing.assert_frame_equal(fixed[FIELDS], template[FIELDS], check_exact=True,
                                      check_dtype=False)
        np.testing.assert_array_equal(fixed[RATE], december[RATE])
        backups = root / "reports" / "submission" / "backups"
        install(first, root / first.name, backups)
        install(second, root / "data" / second.name, backups)


def run_scorer(root=ROOT):
    """Use the same interpreter and command as the challenge instructions."""
    subprocess.run([sys.executable, "score.py", "--predictions", PREDICTIONS.name,
                    "--december-predictions", f"data/{TEMPLATE.name}"],
                   cwd=root, check=True)


def write_audit(name, history, batch, model, predictions, audit):
    known = batch.pickup.isin(model.cities) & batch.delivery.isin(model.cities)
    missing = batch.market_index.isna()
    observed = batch.market_index.groupby(batch.date).transform("count")
    rates = predictions.set_index(ID)[RATE].reindex(batch.index)
    masks = {"All": batch.date.notna(), "November": batch.date.dt.month.eq(11),
             "December": batch.date.dt.month.eq(12), "Known cities": known,
             "New city": ~known, "Weight or index issue": input_issues(batch)}
    rows = []
    for label, mask in masks.items():
        part = rates.loc[mask]
        rows.append({"segment": label, "loads": len(part), "min": part.min(),
                     "median": part.median(), "mean": part.mean(), "max": part.max()})
    retained = training_mask(history, history[TARGET] / history.distance)
    details = {
        "model": name, "config_sha256": STEP10_SHA256, "training_loads": len(history),
        "retained_for_regression": int(retained.sum()), "last_training_date": str(history.date.max().date()),
        "predictions": len(predictions), "template_order_verified": True,
        "new_city_fallbacks": int((~known).sum()),
        "missing_weights": int(batch.weight.isna().sum()),
        "nonpositive_weights": int(batch.weight.le(0).sum()),
        "same_day_index_fills": int((missing & observed.gt(0)).sum()),
        "historical_index_fills": int((missing & observed.eq(0)).sum()),
        "december_chart_rows": len(audit),
        "december_chart_historical_fills": int(audit.historical_fallback.sum()),
        "python": sys.version.split()[0],
        "packages": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "lightgbm",
                                               "scipy", "matplotlib"]},
        "output_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                          for p in [PREDICTIONS, TEMPLATE, CHART]},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORTS / "prediction_summary.csv", index=False, float_format="%.2f")
    (REPORTS / "submission_audit.json").write_text(json.dumps(details, indent=2) + "\n",
                                                   encoding="utf-8")
    print(summary.round(2).to_string(index=False))


def main():
    name = verify_frozen()
    history = load_history()
    batch, order = load_inputs()
    if not history.index.intersection(batch.index).empty or history.date.max() >= batch.date.min():
        raise ValueError("Training and validation histories overlap.")
    template = pd.read_csv(TEMPLATE)
    print(f"Refitting {name} on {len(history):,} historical loads.", flush=True)
    with threadpool_limits(limits=THREADS):
        model = fit_model(frozen_model, history)
        rates = predict(model, batch)
        predictions = align_predictions(rates, order)
        december, audit = forecast_december(model, history, template, batch)
    save_pair(predictions, december, template)
    run_scorer()
    write_audit(name, history, batch, model, predictions, audit)


if __name__ == "__main__":
    main()
