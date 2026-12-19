"""Tests of the Step 11B backtests and descriptive checks on synthetic inputs."""
import unittest
from functools import partial

import numpy as np
import pandas as pd

import investigate_drift as drift
from ensemble import MarketIndex
from test_ensemble import shipments
from validation import FEATURES, fit_model, predict


class DevelopmentTests(unittest.TestCase):
    def test_windows_and_reserved_dates(self):
        dev = pd.DataFrame({"date": pd.date_range("2025-01-01", "2025-08-31")})
        splits = list(drift.windows(dev))
        self.assertEqual([name for name, _, _ in splits], [*drift.PRIMARY, "Apr-May", "Jun-Jul"])
        for _, history, test in splits:
            self.assertLess(history.date.max(), test.date.min())
            self.assertEqual(test.date.dt.month.nunique(), 2)
            self.assertFalse(history.index.intersection(test.index).size)
        self.assertFalse(splits[0][2].index.intersection(splits[1][2].index).size)
        dev.loc[len(dev)] = [pd.Timestamp("2025-09-01")]
        with self.assertRaisesRegex(ValueError, "before September"):
            list(drift.windows(dev))

    def test_all_errors_count_and_ids_must_align(self):
        y = pd.Series([100, 100, 4000], index=list("abc"))
        p = pd.Series([90, 90, 100], index=y.index)
        row = drift.score(y, p)
        self.assertAlmostEqual(row["mae"], 3920 / 3)
        self.assertAlmostEqual(row["median_signed_pct"], -10)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            drift.score(y, p.iloc[::-1])

    def test_daily_context_ignores_other_dates_and_falls_back_without_peers(self):
        train = pd.DataFrame({"date": pd.to_datetime(["2025-01-06", "2025-01-07"]),
                              "market_index": [0.9, 0.8]})
        x = pd.DataFrame({"date": pd.to_datetime(["2025-02-03"] * 3 + ["2025-02-04"]),
                          "market_index": [1.0, np.nan, 1.4, np.nan]})
        frame = drift.context(x, MarketIndex().fit(train))
        np.testing.assert_allclose(frame.daily_index, [1.2, 1.2, 1.2, 0.8])
        np.testing.assert_allclose(frame.market_index, [1.0, 1.2, 1.4, 0.8])

    def test_model_invariance_to_outcomes_order_and_other_days(self):
        train, future = shipments()
        for name in drift.RECIPES:
            with self.subTest(name=name):
                model = fit_model(partial(drift.CalendarModel, name), train)
                before = predict(model, future)
                other = future.assign(posted_rate=-9, quote_signal=99).iloc[::-1]
                np.testing.assert_allclose(before, predict(model, other).loc[before.index])
                first = future.loc[future.date.eq(future.date.min()), FEATURES]
                np.testing.assert_allclose(before.loc[first.index], predict(model, first))
                self.assertTrue((np.isfinite(before) & before.gt(0)).all())

    def test_trend_removes_annual_terms_and_keeps_quarter_ramp(self):
        train, _ = shipments()
        x = train[FEATURES]
        model = drift.CalendarRate("Trend")
        design = model._design(x, fit=True)
        self.assertEqual(design.shape[1], drift.CalendarRate("Annual")._design(x, fit=True).shape[1] - 1)
        a, b, c = [model._design(x.assign(date=pd.Timestamp(day))) for day in
                   ["2025-04-01", "2025-05-01", "2025-06-01"]]
        np.testing.assert_allclose(a[:, :-1], b[:, :-1])
        np.testing.assert_allclose(b[:, -1] - a[:, -1], 30)
        self.assertFalse(np.array_equal(b[:, :-1], c[:, :-1]))


class DiagnosticTests(unittest.TestCase):
    def test_change_uses_index_only_and_equal_weight_for_each_date(self):
        dates = pd.date_range("2025-04-01", periods=22)
        index = pd.Series([1.0] * 10 + [1.2] * 12, index=dates)
        errors = pd.Series([0.] * 10 + [-1.] * 12, index=dates)
        observed = drift.largest_change(index, errors)
        self.assertEqual(observed["break_date"], dates[10])
        self.assertAlmostEqual(observed["index_change"], .2)
        self.assertAlmostEqual(observed["error_change_pp"], -1)
        self.assertEqual(drift.largest_change(index)["break_date"], dates[10])
        self.assertEqual(drift.largest_change(index, -errors)["break_date"], dates[10])
        with self.assertRaises(ValueError):
            drift.largest_change(index.drop(dates[4]))
        with self.assertRaises(ValueError):
            drift.largest_change(index, errors.iloc[::-1])

    def test_no_pooled_win_can_override_a_failed_check(self):
        cases = [drift.REFERENCE, "pass", "tie", "late", "bias", "stress"]
        rows = []
        for model in cases:
            for window in drift.PRIMARY:
                for period in ["full", "second"]:
                    loss = 10. if model == drift.REFERENCE else 9.
                    bias = -.1
                    if window == drift.PRIMARY[-1]:
                        if model == "tie" and period == "full":
                            loss = 10.
                        if model == "late" and period == "second":
                            loss = 10.1
                        if model == "bias" and period == "second":
                            bias = -.2
                    rows.append([model, window, period, loss, bias])
        results = pd.DataFrame(rows, columns=["model", "window", "period", "mae", "median_signed_pct"])
        pooled = pd.DataFrame({"model": cases, "stress_mae": [11, 11, 10, 10, 10, 11.01]})
        screened = drift.screen(results, pooled)
        self.assertEqual(screened.loc[screened.passes, "model"].tolist(), ["pass"])
        self.assertTrue(pd.isna(screened.passes.iloc[0]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            drift.screen(results.iloc[:-1], pooled)


if __name__ == "__main__":
    unittest.main()
