"""Tests for the simple double-top heuristic."""
import unittest

import pandas as pd

from src.pattern_recognition import (
    detect_chart_patterns,
    detect_double_bottom,
    detect_double_top,
    detect_double_tops,
    detect_head_and_shoulders,
    detect_inverse_head_and_shoulders,
    detect_support_resistance,
)


def make_ohlc(values):
    dates = pd.date_range("2026-01-01", periods=len(values))
    close = pd.Series(values, dtype=float, index=dates)
    return pd.DataFrame({"Open": close, "High": close + 0.1,
                         "Low": close - 0.1, "Close": close})


class PatternTests(unittest.TestCase):
    def test_detects_approximate_double_top(self):
        prices = pd.Series([8, 9, 10, 12, 10, 9, 8, 9, 10, 11.9, 10, 8, 7, 8, 9])
        self.assertEqual(detect_double_tops(prices), [9])

    def test_returns_empty_when_too_short_or_no_match(self):
        self.assertEqual(detect_double_tops(pd.Series([1.0, 2.0, 1.0])), [])
        self.assertEqual(detect_double_tops(pd.Series(range(1, 31))), [])

    def test_rejects_missing_values(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            detect_double_tops(pd.Series([1.0, 2.0, float("nan")]))

    def test_detects_double_top_with_date_and_price(self):
        result = detect_double_top(make_ohlc([8, 10, 8, 7, 8, 9.9, 7, 6]), window=1, min_separation=3)
        self.assertTrue(result)
        self.assertEqual(result[0]["name"], "Double Top")
        self.assertEqual(result[0]["formed_date"], pd.Timestamp("2026-01-06"))
        self.assertEqual(result[0]["date"], pd.Timestamp("2026-01-08"))
        self.assertGreater(result[0]["price_level"], 9)
        self.assertEqual(result[0]["status"], "Confirmed")

    def test_detects_double_bottom_with_date_and_price(self):
        result = detect_double_bottom(make_ohlc([10, 8, 10, 11, 10, 8.1, 11, 12]), window=1, min_separation=3)
        self.assertTrue(result)
        self.assertEqual(result[0]["name"], "Double Bottom")
        self.assertAlmostEqual(result[0]["price_level"], 7.95)
        self.assertEqual(result[0]["status"], "Confirmed")

    def test_detects_head_and_shoulders(self):
        result = detect_head_and_shoulders(make_ohlc([8, 11, 8, 12, 8, 11, 8]), window=1, min_separation=2)
        self.assertTrue(result)
        self.assertEqual(result[0]["name"], "Head and Shoulders")
        self.assertEqual(result[0]["formed_date"], pd.Timestamp("2026-01-06"))
        self.assertGreater(result[0]["head_level"], result[0]["price_level"])
        self.assertEqual(result[0]["status"], "Unconfirmed")

    def test_detects_inverse_head_and_shoulders(self):
        result = detect_inverse_head_and_shoulders(make_ohlc([12, 9, 12, 8, 12, 9.1, 12]), window=1, min_separation=2)
        self.assertTrue(result)
        self.assertEqual(result[0]["name"], "Inverse Head and Shoulders")
        self.assertEqual(result[0]["formed_date"], pd.Timestamp("2026-01-06"))
        self.assertLess(result[0]["head_level"], result[0]["price_level"])
        self.assertEqual(result[0]["status"], "Unconfirmed")

    def test_detects_repeated_support_and_resistance(self):
        frame = make_ohlc([10, 8, 10, 8.1, 10, 8, 10])
        results = detect_support_resistance(frame, window=1, min_touches=2, min_separation=2)
        self.assertTrue(any(item["name"] == "Support" for item in results))
        self.assertTrue(any(item["name"] == "Resistance" for item in results))
        self.assertTrue(all(item["touches"] >= 2 for item in results))

    def test_nearby_support_swings_do_not_create_duplicate_levels(self):
        frame = make_ohlc([10, 8.00, 10, 8.01, 10, 7.99, 10, 8.02, 10, 8.01, 10, 7.98, 10])
        results = detect_support_resistance(frame, window=1, tolerance=0.02,
                                            min_touches=2, min_separation=5)
        supports = [item for item in results if item["name"] == "Support"]
        self.assertEqual(len(supports), 1)
        self.assertGreaterEqual(supports[0]["touches"], 2)
        for first, second in zip(supports, supports[1:]):
            self.assertGreater(abs(first["price_level"] - second["price_level"]) / min(first["price_level"], second["price_level"]), 0.02)

    def test_all_detectors_require_ohlc_for_frame_input(self):
        with self.assertRaisesRegex(ValueError, "High, Low, and Close"):
            detect_chart_patterns(pd.DataFrame({"Close": [1, 2, 1]}))

    def test_combined_detector_returns_named_dated_price_candidates(self):
        frame = make_ohlc([8, 10, 8, 7, 8, 8.5, 8, 9.9, 8, 6])
        results = detect_chart_patterns(frame, window=1, min_separation=3)
        self.assertTrue(any(item["name"] == "Double Top" for item in results))
        for item in results:
            self.assertTrue(item["name"])
            self.assertIsInstance(item["date"], pd.Timestamp)
            self.assertGreater(item["price_level"], 0)
            self.assertIn(item["status"], {"Confirmed", "Unconfirmed"})
            self.assertTrue(item["validation"])

    def test_double_top_confirmation_respects_as_of_cutoff(self):
        frame = make_ohlc([8, 10, 8, 7, 8, 9.9, 7, 6])
        before_break = detect_double_top(frame, window=1, tolerance=0.03,
                                         min_separation=3, as_of="2026-01-07")
        full_history = detect_double_top(frame, window=1, tolerance=0.03, min_separation=3)
        self.assertTrue(before_break)
        self.assertEqual(before_break[0]["status"], "Unconfirmed")
        self.assertEqual(full_history[0]["status"], "Confirmed")
        self.assertGreater(full_history[0]["date"], before_break[0]["date"])


if __name__ == "__main__":
    unittest.main()
