"""Step 10 regression tests. No client shipment data required."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_ensembles import select
from ensemble import MarketIndex, RouteAdjustment, frozen_model
from validation import FEATURES, fit_model, predict


def shipments():
    rng = np.random.default_rng(17)
    i = np.arange(300)
    day = pd.to_datetime("2025-01-01") + pd.to_timedelta(i // 5, unit="D")
    city = np.array(list("ABCDEF"))
    a = i % 6
    b = (a + 1 + (i // 6) % 4) % 6
    loads = pd.DataFrame({
        "pickup": city[a], "delivery": city[b], "pickup_lat": 31.0 + a,
        "delivery_lat": 31.0 + b, "pickup_lon": -92.0 + a, "delivery_lon": -92.0 + b,
        "distance": 100.0 + 75 * abs(a - b) + rng.uniform(0, 30, len(i)),
        "equipment": np.array(["Dry Van", "Reefer", "Flatbed"])[(i // 4) % 3],
        "weight": rng.uniform(9000, 45000, len(i)), "date": day,
        "market_index": 1 + 0.06 * np.sin(i / 10),
    })
    loads["posted_rate"] = loads.distance * (1.8 + 0.2 * loads.market_index + 0.02 * a)
    train = loads.iloc[:260].copy()
    test = loads.iloc[260:].copy()
    test.loc[260, "pickup"] = "New city"
    test.loc[261, "market_index"] = np.nan
    test.loc[262, "weight"] = np.nan
    test.loc[263, "weight"] *= -1
    return train, test


class MarketTests(unittest.TestCase):
    def test_peers_stay_within_date_and_preserve_observations(self):
        old = pd.DataFrame({"date": pd.to_datetime(["2025-01-06", "2025-01-07"]),
                            "market_index": [0.7, 0.9]})
        x = pd.DataFrame({"date": pd.to_datetime(["2025-01-13"] * 3 + ["2025-01-14"]),
                          "market_index": [1.0, 1.4, np.nan, np.nan]})
        context = MarketIndex().fit(old)
        np.testing.assert_allclose(context.transform(x).market_index, [1.0, 1.4, 1.2, 0.9])
        np.testing.assert_allclose(context.transform(x, peers=False).market_index, [1.0, 1.4, 0.7, 0.9])
        self.assertEqual(x.market_index.isna().sum(), 2)


class RouteTests(unittest.TestCase):
    def test_direction_shrinkage_and_unknown_route(self):
        train = pd.DataFrame({"pickup": list("AACCCCBBBB"), "delivery": list("BBBBBBAAAA")})
        r = [.08, .12, .09, .11, .10, .10, -.08, -.12, -.10, -.10]
        model = RouteAdjustment().fit(train, r)
        x = pd.DataFrame({"pickup": list("ACBCC"), "delivery": list("BBAAB")})
        ab, cb, ba, ca, repeated = model.predict(x)
        self.assertTrue(0 < ab < cb < .1)
        self.assertLess(ba, 0)
        self.assertEqual(ca, 0)
        self.assertEqual(cb, repeated)

    def test_no_evidence_of_persistent_route_effect(self):
        x = pd.DataFrame({"pickup": list("AABB"), "delivery": list("BBAA")})
        for frame, residual in [(x, [-1, 1, -1, 1]), (x.iloc[[0, 2]], [1, -1])]:
            np.testing.assert_array_equal(RouteAdjustment().fit(frame, residual).predict(x), 0.0)


class DecisionTests(unittest.TestCase):
    def test_stress_and_window_guards_then_simplicity(self):
        scores = pd.DataFrame([
            [10, 10, 10, 11, 10, 1], [11, 11, 11, 10, 11, 1],
            [5, 11, 8, 8, 9, 1], [8, 8, 8, 10.1, 9, 1], [8, 8, 8, 9, 10.1, 1],
            [9, 9, 9, 9, 9, 2], [9.05, 9.05, 9.05, 9, 9, 1],
        ], index=["Hist63", "Light31", "unstable", "bad city", "bad inputs", "pair", "single"],
           columns=["may_jun_mae", "jul_aug_mae", "mae", "city_mae", "input_stress_mae", "members"])
        self.assertEqual(select(scores), "single")
        self.assertEqual(select(scores.iloc[:2]), "Hist63")


class FrozenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, cls.future = shipments()
        with threadpool_limits(limits=2):
            cls.model = fit_model(frozen_model, train)

    def test_rates_are_positive_and_ignore_future_prices_and_quotes(self):
        a = predict(self.model, self.future)
        b = predict(self.model, self.future.assign(posted_rate=-1, quote_signal=0))
        self.assertTrue(a.gt(0).all() and np.isfinite(a).all())
        np.testing.assert_allclose(a, b)

    def test_order_date_isolation_and_single_load_fallback(self):
        a = predict(self.model, self.future)
        b = predict(self.model, self.future.sample(frac=1, random_state=1))
        np.testing.assert_allclose(a, b.loc[a.index])
        first = self.future.iloc[:5]
        np.testing.assert_allclose(a.loc[first.index], predict(self.model, first))
        one = self.future.iloc[[1]][FEATURES]
        np.testing.assert_allclose(self.model.predict(one), self.model.predict(one, peers=False))

    def test_unseen_city_uses_coordinate_model_without_route_offset(self):
        row = self.future.iloc[[0]][FEATURES]
        prepared = self.model.market.transform(row)
        expected = self.model.models[True, "Smooth"].predict(prepared)
        np.testing.assert_allclose(self.model.predict(row), expected)
        for adjustment in self.model.adjustments.values():
            np.testing.assert_array_equal(adjustment.predict(row), 0.0)


if __name__ == "__main__":
    unittest.main()
