"""Tests for combining technical context, ML output, and pattern candidates."""
import unittest

import numpy as np
import pandas as pd

from src.hybrid_analysis import build_hybrid_analysis
from src.technical_indicators import add_technical_indicators


class HybridAnalysisTests(unittest.TestCase):
    def test_summary_combines_prediction_indicators_and_patterns(self):
        close = 100 + np.sin(np.arange(80) / 3) * 3 + np.arange(80) * 0.1
        prices = pd.DataFrame({"Close": close}, index=pd.date_range("2026-01-01", periods=80))
        enriched = add_technical_indicators(prices)
        pattern = {"name": "Support", "date": enriched.index[-1], "price_level": 100.0}
        result = build_hybrid_analysis(enriched, "Up", 0.61, [pattern])
        self.assertEqual(result["direction"], "Up")
        self.assertIn("RSI (14)", result["indicator_signals"])
        self.assertEqual(result["pattern_names"], ["Support"])
        self.assertIn("do not guarantee", result["summary"])
        self.assertNotIn("Buy", result["summary"])
        self.assertNotIn("Sell", result["summary"])

    def test_no_patterns_are_reported_cautiously(self):
        prices = add_technical_indicators(pd.DataFrame({"Close": np.arange(1.0, 81.0)}))
        result = build_hybrid_analysis(prices, "Down", 0.55, [])
        self.assertEqual(result["patterns"], [])
        self.assertIn("No chart patterns", result["summary"])


if __name__ == "__main__":
    unittest.main()
