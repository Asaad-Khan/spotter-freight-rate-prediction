"""Submission contract tests using synthetic rates and public ID conventions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import predict_submission as final
import score
from test_december import template


def fake_rates():
    ids = pd.Index(sorted(score.EXPECTED_IDS), name="load_id")
    return pd.Series(100.007 + np.arange(len(ids)), index=ids)


class AlignmentTests(unittest.TestCase):
    def test_template_and_model_have_different_orders(self):
        rates = fake_rates()
        order = rates.index[::-1]
        result = final.align_predictions(rates.sample(frac=1, random_state=8), order)
        self.assertEqual(list(result), ["load_id", "predicted_rate"])
        self.assertEqual(result.load_id.tolist(), order.tolist())
        np.testing.assert_array_equal(result.predicted_rate, rates.round(2).to_numpy()[::-1])
        self.assertEqual(result.predicted_rate.iloc[-1], 100.01)

    def test_invalid_keys_rejected_on_either_side(self):
        rates = fake_rates()
        tail = rates.index[1:]
        for keys in [tail, tail.append(tail[:1]), tail.insert(0, None), tail.insert(0, "bad-id")]:
            with self.assertRaises(ValueError):
                final.align_predictions(rates, keys)
            with self.assertRaises(ValueError):
                final.align_predictions(pd.Series(1., index=keys), rates.index)

    def test_invalid_rates_and_rounding_to_zero_fail(self):
        rates = fake_rates()
        for value in [np.nan, np.inf, -.5, 0, .001]:
            rates.iloc[0] = value
            with self.assertRaisesRegex(SystemExit, "predicted_rate"):
                final.align_predictions(rates, rates.index)


class FileTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "data").mkdir()
        self.first = self.root / "validation_predictions.csv"
        self.second = self.root / "data" / "december_chart_inputs.csv"
        self.raw = template()
        self.raw.to_csv(self.second, index=False)
        self.fixed = self.raw.assign(predicted_rate=np.arange(31) + 800.25)
        self.rates = fake_rates()
        self.result = final.align_predictions(self.rates, self.rates.index)

    def make_batch(self):
        x = pd.DataFrame(1., index=self.rates.index, columns=final.FEATURES)
        x["date"] = np.resize(pd.date_range("2025-11-01", "2025-12-31"), len(x))
        x["pickup"], x["delivery"], x["equipment"] = "Town A", "Town B", "Dry Van"
        x["quote_signal"], x["posted_rate"] = "unavailable", -123
        x.loc[x.index[:3], "weight"] = [np.nan, -20000, 0]
        x.loc[x.index[1], "market_index"] = np.nan
        self.result.iloc[::-1].assign(predicted_rate=np.nan).to_csv(self.first, index=False)
        return x

    def test_input_projection_keeps_imperfect_loads(self):
        x = self.make_batch()
        source = self.root / "loads.csv"
        x.sample(frac=1, random_state=1).to_csv(source)
        batch, order = final.load_inputs(source, self.first)
        self.assertEqual(batch.columns.tolist(), final.FEATURES)
        self.assertEqual(len(batch), 12000)
        self.assertTrue(batch.date.is_monotonic_increasing)
        self.assertTrue(order.equals(x.index[::-1]))
        self.assertEqual(final.input_issues(batch).sum(), 3)
        self.assertEqual(batch.market_index.isna().sum(), 1)

    def test_bad_validation_dates_mileage_and_ids(self):
        x = self.make_batch()
        source = self.root / "loads.csv"
        for invalid in [x.assign(date="2025-10-01"), x.assign(distance=0), x.iloc[1:]]:
            invalid.to_csv(source)
            with self.assertRaises(ValueError):
                final.load_inputs(source, self.first)

    def test_safe_replacement_and_repeat_run(self):
        self.first.write_bytes(b"previous file")
        original = self.second.read_bytes()
        final.save_pair(self.result, self.fixed, self.raw, self.root)
        initial = (self.first.read_bytes(), self.second.read_bytes())
        self.assertIn(b"TE-000001,100.01\n", initial[0])
        final.save_pair(self.result, self.fixed, pd.read_csv(self.second), self.root)
        self.assertEqual(initial, (self.first.read_bytes(), self.second.read_bytes()))
        backups = sorted((self.root / "reports" / "submission" / "backups").glob("*.csv"))
        self.assertCountEqual([p.read_bytes() for p in backups], [b"previous file", original])

    def test_bad_second_file_does_not_replace_either_file(self):
        self.first.write_bytes(b"keep me")
        original = self.second.read_bytes()
        with self.assertRaisesRegex(SystemExit, "December"):
            final.save_pair(self.result, self.fixed.assign(predicted_rate=-1), self.raw, self.root)
        self.assertEqual(self.first.read_bytes(), b"keep me")
        self.assertEqual(self.second.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
