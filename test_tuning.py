"""Small regression tests using synthetic freight rows only."""
import unittest
from functools import partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from boosting import FreightBooster, make_candidate, reference_model
from tune_models import BASE, boundary_checks, select, specification
from validation import fit_model, predict


def example_loads():
    i = np.arange(150)
    frame = pd.DataFrame({
        "pickup": np.where(i % 2, "A", "B"), "delivery": "C",
        "pickup_lat": 31 + i % 2, "pickup_lon": -90, "delivery_lat": 40, "delivery_lon": -91,
        "date": pd.date_range("2025-01-01", periods=len(i)),
        "distance": 280 + i, "equipment": np.array(["Flatbed", "Dry Van", "Reefer"])[i % 3],
        "weight": 25000 + i * 100, "market_index": 1 + np.sin(i / 4) / 20,
    })
    frame["posted_rate"] = frame.distance * (2.2 + np.cos(i / 7) / 10)
    frame["quote_signal"] = frame.posted_rate
    future = frame.iloc[120:].copy()
    future.loc[120, ["weight", "market_index"]] = np.nan
    future.loc[121, "pickup"] = "New city"
    return frame.iloc[:120], future


class TuningTests(unittest.TestCase):
    def test_both_windows_must_improve_or_tie(self):
        old = dict(mae=9, may_jun_mae=10, jul_aug_mae=8, leaf_budget=100, alpha=10)
        unstable = dict(old, mae=8.5, may_jun_mae=8, jul_aug_mae=9)
        self.assertIs(select([old, unstable]), old)

    def test_prefer_smaller_model_within_five_cents(self):
        large = dict(mae=9, may_jun_mae=9, jul_aug_mae=9, leaf_budget=500, alpha=10)
        best = dict(large, mae=8.9, may_jun_mae=8.9, jul_aug_mae=8.9)
        small = dict(large, mae=8.94, may_jun_mae=8.94, jul_aug_mae=8.94, leaf_budget=100)
        self.assertIs(select([large, best, small]), small)

    def test_followup_grid(self):
        checks = list(boundary_checks())
        self.assertEqual(len({tuple(sorted(p.items())) for p in checks}), 12)
        self.assertNotIn(BASE, checks)
        self.assertNotIn(dict(BASE, alpha=10.0), checks)

    def test_model_replay_and_feature_isolation(self):
        train, future = example_loads()
        altered = future.assign(quote_signal=-1, posted_rate=1)
        with threadpool_limits(limits=2):
            for family in ("LightGBM", "HistGB"):
                with self.subTest(family=family):
                    old = fit_model(partial(FreightBooster, family, "ridge_residual"), train)
                    config = specification(family, BASE)
                    new = fit_model(partial(make_candidate, config), train)
                    values = predict(new, future)
                    np.testing.assert_allclose(values, predict(old, future))
                    np.testing.assert_allclose(values, predict(new, altered))
                    self.assertTrue(np.isfinite(values).all() and values.gt(0).all())

    def test_zero_correction_recovers_tuned_ridge(self):
        train, future = example_loads()
        ridge = fit_model(lambda: reference_model(alpha=10.0), train)
        config = specification("LightGBM", dict(BASE, alpha=10.0, rounds=5, scale=0.0))
        hybrid = fit_model(partial(make_candidate, config), train)
        np.testing.assert_allclose(predict(hybrid, future), predict(ridge, future))


if __name__ == "__main__":
    unittest.main()
