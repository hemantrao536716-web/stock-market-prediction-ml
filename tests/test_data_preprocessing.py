"""Tests for offline demo data, validation, and yfinance result handling."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data_preprocessing import create_demo_data, download_stock_data, validate_price_data


class DataPreprocessingTests(unittest.TestCase):
    def test_demo_data_is_repeatable_and_valid(self):
        first = create_demo_data(120)
        second = create_demo_data(120)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(validate_price_data(first)), 120)
        self.assertTrue((first["High"] >= first[["Open", "Close"]].max(axis=1)).all())

    def test_demo_data_can_align_with_an_offline_historical_selection(self):
        end = pd.Timestamp("2010-06-30")
        data = create_demo_data(120, end=end)
        self.assertLessEqual(data.index[-1], end)
        self.assertGreater(data.index[-1], end - pd.Timedelta(days=4))
        self.assertEqual(len(data), 120)

    def test_demo_data_rejects_too_few_rows(self):
        with self.assertRaises(ValueError):
            create_demo_data(10)

    def test_validation_removes_incomplete_rows_and_rejects_bad_prices(self):
        prices = pd.DataFrame({"Close": [10.0, np.nan, 11.0]})
        self.assertEqual(len(validate_price_data(prices)), 2)
        with self.assertRaisesRegex(ValueError, "positive"):
            validate_price_data(pd.DataFrame({"Close": [10.0, -1.0]}))

    def test_validation_checks_ohlc_range(self):
        prices = pd.DataFrame({"Open": [10.0, 10.0], "High": [9.0, 11.0],
                               "Low": [8.0, 9.0], "Close": [8.5, 10.5]})
        with self.assertRaisesRegex(ValueError, "high"):
            validate_price_data(prices)

    def test_validation_rejects_negative_volume(self):
        with self.assertRaisesRegex(ValueError, "Volume"):
            validate_price_data(pd.DataFrame({"Close": [10.0, 11.0], "Volume": [10, -1]}))

    def test_download_flattens_yfinance_multiindex(self):
        columns = pd.MultiIndex.from_product([["Close", "Open"], ["ABC"]])
        fake_data = pd.DataFrame([[10.0, 9.0], [11.0, 10.0]],
                                  index=pd.date_range("2025-01-01", periods=2), columns=columns)
        fake_yfinance = types.SimpleNamespace(download=lambda *args, **kwargs: fake_data.copy())
        with patch.dict(sys.modules, {"yfinance": fake_yfinance}):
            result = download_stock_data(" abc ", "1y")
        self.assertEqual(list(result.columns), ["Close", "Open"])
        self.assertEqual(len(result), 2)

    def test_download_includes_selected_end_date(self):
        fake_data = pd.DataFrame({"Close": [10.0, 11.0]}, index=pd.date_range("2026-01-01", periods=2))
        calls = {}

        def fake_download(*args, **kwargs):
            calls.update(kwargs)
            return fake_data

        fake_yfinance = types.SimpleNamespace(download=fake_download)
        with patch.dict(sys.modules, {"yfinance": fake_yfinance}):
            download_stock_data("ABC", start="2026-01-01", end="2026-01-31")
        self.assertEqual(calls["start"], "2026-01-01")
        self.assertEqual(calls["end"], "2026-02-01")


if __name__ == "__main__":
    unittest.main()
