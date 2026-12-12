"""Tests per-ticker reporting without substituting synthetic data."""
import unittest
from unittest.mock import patch

import pandas as pd

from src.multi_stock_validation import compare_stock_universe


class MultiStockValidationTests(unittest.TestCase):
    def test_unavailable_ticker_does_not_stop_other_results(self):
        dates = pd.bdate_range("2024-01-01", periods=130)
        valid = pd.DataFrame({"Close": range(100, 230)}, index=dates)
        metric = {"accuracy": .5, "precision": .5, "recall": .5, "f1": .5,
                  "confusion_matrix": [[6, 6], [6, 7]]}
        metrics = {"development_samples": 80, "validation_samples": 50, "test_samples": 25,
                   "test_start": "2024-06-01", "test_end": "2024-07-01", "selected_model": "Logistic Regression",
                   "models": {name: {"validation": metric, "test": metric, "best_params": {"feature_set": "test"}}
                              for name in ("Random Forest", "Logistic Regression")},
                   "baseline_details": {"validation": metric, "test": metric, "test_class": "Up"}}

        def fake_download(symbol, **kwargs):
            if symbol == "BAD":
                raise ValueError("no history")
            return valid

        with patch("src.multi_stock_validation.download_stock_data", side_effect=fake_download):
            result = compare_stock_universe(["GOOD", "BAD"], evaluator=lambda _: metrics)

        self.assertEqual(set(result["ticker"]), {"GOOD", "BAD"})
        self.assertEqual(result.loc[result.ticker == "GOOD", "status"].iloc[0], "Evaluated on Yahoo Finance data")
        self.assertEqual(result.loc[result.ticker == "BAD", "status"].iloc[0], "Unavailable")
        self.assertEqual(len(result.loc[result.ticker == "GOOD"]), 3)
        self.assertIn("no history", result.loc[result.ticker == "BAD", "error"].iloc[0])


if __name__ == "__main__":
    unittest.main()
