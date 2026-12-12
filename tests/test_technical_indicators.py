"""Numerical checks for SMA, EMA, RSI, and MACD."""
import unittest

import numpy as np
import pandas as pd

from src.technical_indicators import add_technical_indicators


class IndicatorTests(unittest.TestCase):
    def test_sma_ema_and_macd_against_pandas_definitions(self):
        close = pd.Series(np.arange(1.0, 81.0))
        output = add_technical_indicators(pd.DataFrame({"Close": close}))
        self.assertAlmostEqual(output["SMA_20"].iloc[19], close.iloc[:20].mean())
        expected_ema = close.ewm(span=20, adjust=False, min_periods=20).mean()
        self.assertAlmostEqual(output["EMA_20"].iloc[-1], expected_ema.iloc[-1])
        expected_macd = (close.ewm(span=12, adjust=False, min_periods=26).mean()
                         - close.ewm(span=26, adjust=False, min_periods=26).mean())
        self.assertAlmostEqual(output["MACD"].iloc[-1], expected_macd.iloc[-1])

    def test_rsi_bounds_and_flat_series(self):
        rising = add_technical_indicators(pd.DataFrame({"Close": np.arange(1.0, 41.0)}))
        self.assertTrue((rising["RSI"].dropna().between(0, 100)).all())
        self.assertEqual(rising["RSI"].iloc[-1], 100)
        flat = add_technical_indicators(pd.DataFrame({"Close": np.ones(40)}))
        self.assertEqual(flat["RSI"].iloc[-1], 50)

    def test_invalid_closes_raise_clear_error(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            add_technical_indicators(pd.DataFrame({"Close": [1.0, np.nan, 2.0]}))
        with self.assertRaisesRegex(ValueError, "positive"):
            add_technical_indicators(pd.DataFrame({"Close": [1.0, 0.0]}))


if __name__ == "__main__":
    unittest.main()
