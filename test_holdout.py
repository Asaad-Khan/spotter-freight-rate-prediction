"""Tests for Step 11. All prices and IDs here are synthetic."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import evaluate_holdout as holdout
import validation


class SplitTests(unittest.TestCase):
    def test_configuration_is_independent_of_format_but_detects_edits(self):
        config = json.loads(holdout.FROZEN.read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            copy = Path(directory) / "model.json"
            copy.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(holdout.verify_frozen(copy), config["name"])
            config["plan"]["route"] = False
            copy.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen"):
                holdout.verify_frozen(copy)

    def test_loader_works_with_unreadable_holdout_prices_and_quotes(self):
        # Interleave months in the file so a positional split would be incorrect.
        dates = np.concatenate([np.resize(pd.date_range("2025-01-01", "2025-08-31"), 38477),
                                np.resize(pd.date_range("2025-09-01", "2025-10-31"), 9523)])
        data = pd.DataFrame({key: 1 for key in holdout.FEATURES}, index=np.arange(len(dates)))
        data["date"] = dates
        data["load_id"] = data.index
        data["posted_rate"] = np.where(data.date.lt("2025-09-01"), "10", "masked")
        data["quote_signal"] = "unavailable"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            data.sample(frac=1, random_state=4).to_csv(path, index=False)
            with patch.object(validation, "SOURCE", path), patch.object(holdout, "SOURCE", path):
                history, future = holdout.load_inputs()
        self.assertTrue(history.posted_rate.eq(10).all())
        self.assertEqual(len(future), 9523)
        self.assertFalse({"posted_rate", "quote_signal", "load_id"} & set(future.columns))
        self.assertLess(history.date.max(), future.date.min())
        bad = future.rename(index={future.index[0]: history.index[0]})
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            holdout.check_split(history, bad)
        with self.assertRaisesRegex(ValueError, "approved"):
            holdout.check_split(history, future.assign(posted_rate=1))

    def test_price_lookup_aligns_by_id_and_rejects_missing_and_duplicate_ids(self):
        frame = pd.DataFrame({"load_id": ["B", "A"], "posted_rate": [10, 20]})
        with patch.object(holdout.pd, "read_csv", return_value=frame):
            np.testing.assert_equal(holdout.read_outcomes(["A", "B"]).to_numpy(), [20, 10])
            with self.assertRaises(ValueError):
                holdout.read_outcomes(["C"])
        with patch.object(holdout.pd, "read_csv", return_value=pd.concat([frame, frame])):
            with self.assertRaises(ValueError):
                holdout.read_outcomes(["A", "B"])


class ScoringTests(unittest.TestCase):
    def test_extreme_errors_count_and_sign_is_prediction_minus_actual(self):
        result = holdout.describe_errors([100, 100, 1000], [90, 110, 100])
        self.assertEqual(result["loads"], 3)
        self.assertAlmostEqual(result["mae"], 920 / 3)
        self.assertAlmostEqual(result["bias"], -300)
        self.assertAlmostEqual(result["median_signed_pct"], -10)
        self.assertEqual(result["under_count"], 2)
        self.assertAlmostEqual(result["within_10_pct"], 200 / 3)

    def test_partial_week_weighting_and_matched_resampling(self):
        dates = pd.Series(pd.date_range("2025-09-01", periods=9))
        values = np.array([1.] * 7 + [10.] * 2)
        errors = pd.DataFrame({"Ensemble": values, "Ridge": values + 3})
        weeks, bands = holdout.weekly_check(dates, errors)
        self.assertEqual(weeks.loads.tolist(), [7, 2])
        self.assertAlmostEqual(bands.iloc[0].dollars, 3)
        savings = bands.set_index("measure").loc["mae_saved"]
        np.testing.assert_allclose(savings[["dollars", "p025", "p975"]], 3)

    def test_route_comparison_requires_same_direction(self):
        dates = pd.Series(pd.to_datetime(["2025-09-01"] * 2 + ["2025-10-01"] * 2))
        routes = pd.DataFrame({"pickup": ["A", "X", "A", "Y"], "delivery": ["B", "Y", "B", "X"]})
        daily, summary = holdout.drift_checks(dates, routes, pd.Series([-1., 5., -3., -4.]))
        self.assertEqual(daily.loads.sum(), 4)
        self.assertEqual(summary.iloc[0].routes_in_both_months, 1)
        self.assertAlmostEqual(summary.iloc[0].median_change_pp, -2)

    def test_reordered_outcomes_are_rejected(self):
        ids = ["a", "b"]
        preds = pd.DataFrame({"Ensemble": [1, 2], "Ridge": [2, 2]}, index=ids)
        actual = pd.Series([1, 2], index=ids[::-1])
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            holdout.score(pd.Series([1, 2], index=ids), preds, actual, preds, preds)


if __name__ == "__main__":
    unittest.main()
