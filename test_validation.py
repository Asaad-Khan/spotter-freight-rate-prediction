"""Guards for temporal ordering, city holdouts and feature isolation on synthetic data."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import permutations
from unittest.mock import Mock

import numpy as np
import pandas as pd

import audit_data
import score
import validation


class ValidationTests(unittest.TestCase):
    def test_expanding_history_and_one_forecast_per_development_load(self):
        dates = pd.date_range("2025-01-01", "2025-08-31").repeat(2)
        data = pd.DataFrame({"date": dates}).sample(frac=1, random_state=39)
        splits = list(validation.temporal_splits(data))
        self.assertEqual(len(splits), 2)
        expected = [("2025-05-01", "2025-06-30"), ("2025-07-01", "2025-08-31")]
        scored = []
        for (_, train, future), (first, last) in zip(splits, expected):
            self.assertTrue(train.index.equals(data.index[data.date.lt(first)]))
            self.assertTrue(future.index.equals(data.index[data.date.between(first, last)]))
            self.assertLess(train.date.max(), future.date.min())
            scored.extend(future.index)
        self.assertCountEqual(scored, data.index[data.date.ge("2025-05-01")])
        self.assertTrue(splits[0][2].index.isin(splits[1][1].index).all())

    def test_learners_receive_only_predictors_and_no_original_ids(self):
        allowed = {"pickup", "delivery", "distance", "weight", "equipment", "date",
                   "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"}
        frame = pd.DataFrame({key: [1, 2] for key in allowed}, index=["load-8", "load-1"])
        frame = frame.assign(load_id=frame.index, posted_rate=[500., 800.],
                             quote_signal=[500., 800.], arbitrary_extra=9)
        estimator = Mock()
        estimator.predict.return_value = np.array([490., 805.])
        model = validation.fit_model(lambda: estimator, frame)
        result = validation.predict(model, frame)
        fitted, y = estimator.fit.call_args.args
        scored, = estimator.predict.call_args.args
        for inputs in (fitted, scored):
            self.assertCountEqual(inputs.columns, allowed)
            self.assertTrue(inputs.index.equals(pd.RangeIndex(2)))
        np.testing.assert_array_equal(y, [500., 800.])
        self.assertEqual(result.to_dict(), {"load-8": 490., "load-1": 805.})

    def test_city_holdouts_remove_both_directions_and_score_one_new_endpoint(self):
        routes = list(permutations([f"city-{i}" for i in range(16)], 2))
        history = pd.DataFrame(routes, columns=["pickup", "delivery"])
        future = history.set_axis(history.index + 1000)
        excluded = []
        for _, train, test, hidden in validation.city_splits(history, future):
            self.assertEqual(len(hidden), 4)
            self.assertFalse(train.isin(hidden).any().any())
            eligible = future.isin(hidden).sum(axis=1).eq(1)
            pd.testing.assert_frame_equal(test, future.loc[eligible])
            excluded.extend(hidden)
        self.assertEqual(len(excluded), 12)
        self.assertEqual(len(set(excluded)), 12)

    def test_stress_preserves_targets_ids_and_the_source_batch(self):
        # Use 12,000 clean rows to test the calibration without rounding.
        data = pd.DataFrame({"date": pd.Timestamp("2025-07-01"), "posted_rate": 1000.,
                             "weight": 25000., "market_index": 1.}, index=np.arange(12000))
        before = data.copy()
        changed = validation.stress_inputs(data)
        pd.testing.assert_frame_equal(data, before)
        pd.testing.assert_frame_equal(validation.stress_inputs(data), changed)
        pd.testing.assert_frame_equal(changed[["date", "posted_rate"]], data[["date", "posted_rate"]])
        self.assertEqual(changed.weight.isna().sum(), 165)
        self.assertEqual(changed.weight.lt(0).sum(), 145)
        self.assertEqual(changed.market_index.isna().sum(), 249)
        self.assertEqual(validation.input_issues(changed).sum(), 554)


class InputAuditTests(unittest.TestCase):
    def setUp(self):
        self.chart = pd.DataFrame({
            "pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360,
            "equipment": "Dry Van", "weight": 32000,
            "date": pd.date_range("2025-12-01", periods=31).strftime("%Y-%m-%d"),
            "predicted_rate": np.nan,
        })

    def test_before_and_after_inference(self):
        self.assertEqual(audit_data.check_december(self.chart), "blank")
        filled = self.chart.assign(predicted_rate=812.25).iloc[::-1]
        self.assertEqual(audit_data.check_december(filled), "complete")

    def test_invalid_or_partial_chart_rates(self):
        for value in [0, -15, np.nan, np.inf, "invalid"]:
            with self.subTest(value=value):
                rates = [value] + [810.] * 30
                with self.assertRaisesRegex(ValueError, "positive"):
                    audit_data.check_december(self.chart.assign(predicted_rate=rates))

    def test_bad_dates_or_fixed_fields_even_when_blank(self):
        repeated = self.chart.copy()
        repeated.loc[1, "date"] = repeated.loc[0, "date"]
        for frame in (repeated, self.chart.assign(weight=31999), self.chart.assign(pickup="Other")):
            with self.assertRaises(ValueError):
                audit_data.check_december(frame)

    def test_weight_and_index_repairs_do_not_excuse_invalid_mileage(self):
        days = pd.date_range("2025-11-01", "2025-12-31")
        loads = pd.DataFrame({
            "date": days, "pickup": "A", "delivery": "B", "equipment": "Dry Van",
            "pickup_lat": 33., "pickup_lon": -90., "delivery_lat": 38., "delivery_lon": -89.,
            "distance": 400., "weight": 30000., "market_index": 1., "quote_signal": 2.,
        })
        loads.loc[:2, "weight"] = [np.nan, 0, -20000]
        loads.loc[3, "market_index"] = np.nan
        with redirect_stdout(StringIO()):
            audit_data.check_shipments("validation.csv", loads)
            for column, bad in [("distance", 0), ("market_index", np.inf), ("pickup_lat", 110)]:
                with self.subTest(field=column), self.assertRaisesRegex(ValueError, column):
                    audit_data.check_shipments("validation.csv", loads.assign(**{column: bad}))

    def test_rejects_duplicate_ids_bad_header_or_missing_rows(self):
        rows = pd.DataFrame({"load_id": sorted(score.EXPECTED_IDS), "predicted_rate": np.nan})
        for broken in (rows.iloc[1:], rows.iloc[:, ::-1], rows.assign(load_id="duplicate")):
            with self.assertRaises(ValueError):
                audit_data.audit_file("validation_predictions_template.csv", broken)

    def test_rejects_shared_training_ids_or_incorrect_matching_id_sets(self):
        ids = score.EXPECTED_IDS
        audit_data.check_ids({"TR-A"}, ids, ids)
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit_data.check_ids({"TE-000001"}, ids, ids)
        fewer = ids - {"TE-000001"}
        with self.assertRaisesRegex(ValueError, "expected"):
            audit_data.check_ids({"TR-A"}, fewer, fewer)


if __name__ == "__main__":
    unittest.main()
