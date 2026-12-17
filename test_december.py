"""Step 12 tests. Use synthetic prices, coordinates and market indices."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import predict_december as december
from ensemble import frozen_model
from test_ensemble import shipments
from validation import FEATURES, fit_model


def template():
    return pd.DataFrame({
        "pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360,
        "equipment": "Dry Van", "weight": 32000,
        "date": pd.date_range("2025-12-01", periods=31).strftime("%Y-%m-%d"),
        "predicted_rate": np.nan,
    })


class MarketTests(unittest.TestCase):
    def test_excludes_own_observation_and_other_dates(self):
        source = pd.DataFrame({"date": pd.to_datetime(["2025-05-01"] * 3 + ["2025-05-02"] * 2),
                               "market_index": [1.2, .8, np.nan, 1.5, np.nan]},
                              index=["e", "d", "c", "b", "a"])
        result = december.other_loads(source)
        self.assertTrue(result.index.equals(source.index))
        np.testing.assert_allclose(result, [.8, 1.2, 1., np.nan, 1.5], equal_nan=True)
        source.loc["e", "market_index"] = 9.
        self.assertAlmostEqual(december.other_loads(source).loc["e"], result.loc["e"])

    def test_invalid_index_fails(self):
        for value in [np.inf, -1., 0.]:
            day = pd.DataFrame({"date": [pd.Timestamp("2025-12-01")], "market_index": [value]})
            with self.assertRaisesRegex(ValueError, "Invalid"):
                december.daily_market(day)


class DecemberTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, _ = shipments()
        cls.history = train.replace({"A": "Lexington", "B": "Fort Wayne"})
        with threadpool_limits(limits=2):
            cls.model = fit_model(frozen_model, cls.history)
        cls.rows = template()
        cls.source = pd.DataFrame({"date": pd.to_datetime(cls.rows.date),
                                   "market_index": np.linspace(.85, 1.15, 31)})

    def forecast(self, rows, source):
        return december.forecast_december(self.model, self.history, rows, source)

    def test_reconstructs_city_coordinates_in_either_direction(self):
        history = self.history.query("pickup == 'Fort Wayne' or delivery == 'Lexington'")
        history = history[(history.pickup != "Lexington") & (history.delivery != "Fort Wayne")]
        x = december.restore_features(history, self.rows.assign(date=self.source.date))
        self.assertTrue(x.pickup_lat.eq(31).all() and x.delivery_lat.eq(32).all())
        self.assertTrue(x.market_index.isna().all())
        self.assertEqual(x.columns.tolist(), FEATURES)
        conflict = pd.concat([history, history.iloc[:1].assign(pickup_lat=22.)])
        with self.assertRaisesRegex(ValueError, "Multiple"):
            december.restore_features(conflict, self.rows)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            december.restore_features(history, self.rows.assign(delivery="Unknown"))

    def test_order_preservation_and_ignored_price_like_columns(self):
        rows = self.rows.sample(frac=1, random_state=8)
        before = rows.copy()
        result, audit = self.forecast(rows, self.source)
        pd.testing.assert_frame_equal(rows, before)
        pd.testing.assert_frame_equal(result[december.FIELDS], rows[december.FIELDS])
        self.assertTrue(audit.observed_indices.eq(1).all())
        self.assertTrue(result.predicted_rate.gt(0).all())
        contaminated = self.source.assign(quote_signal=-9, posted_rate=777).iloc[::-1]
        other, _ = self.forecast(rows.assign(predicted_rate=123), contaminated)
        pd.testing.assert_frame_equal(result, other)

    def test_matches_frozen_batch_and_fallback_with_no_observations(self):
        dates = self.source.date
        x = december.restore_features(self.history, self.rows.assign(date=dates))
        a = self.source.copy()
        a.loc[0, "market_index"] = np.nan
        b = a.assign(market_index=a.market_index + .1)
        combined = pd.concat([x.assign(market_index=a.market_index),
                              x.assign(market_index=b.market_index), x], ignore_index=True)
        expected = self.model.predict(combined)[-len(x):]
        result, audit = self.forecast(self.rows, pd.concat([a, b], ignore_index=True))
        np.testing.assert_allclose(result.predicted_rate, expected.round(2))
        self.assertEqual(audit.historical_fallback.sum(), 1)
        self.assertEqual(audit.observed_indices.iloc[0], 0)
        fallback = self.model.predict(x.iloc[:1], peers=False)[0]
        self.assertEqual(result.predicted_rate.iloc[0], round(fallback, 2))

    def test_date_isolation(self):
        altered = self.source.copy()
        altered.loc[2, "market_index"] = 1.8
        a, _ = self.forecast(self.rows, self.source)
        b, _ = self.forecast(self.rows, altered)
        self.assertEqual(a.index[a.predicted_rate.ne(b.predicted_rate)].tolist(), [2])

    def test_rejects_bad_chart_shape_dates_or_load(self):
        wrong = self.rows.copy()
        wrong.loc[4, "date"] = wrong.loc[3, "date"]
        for rows in [wrong, self.rows.iloc[:-1], self.rows.assign(extra=1)]:
            with self.assertRaises(ValueError):
                self.forecast(rows, self.source)
        with self.assertRaisesRegex(SystemExit, "distance"):
            self.forecast(self.rows.assign(distance=361), self.source)


if __name__ == "__main__":
    unittest.main()
