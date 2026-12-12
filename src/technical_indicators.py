"""Technical indicators implemented with straightforward Pandas operations."""
import pandas as pd


def add_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of OHLCV data with SMA, EMA, RSI, and MACD columns."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Input data must be a non-empty pandas DataFrame.")
    if "Close" not in data.columns:
        raise ValueError("Input data must include a 'Close' column.")
    result = data.copy()
    close = pd.to_numeric(result["Close"], errors="coerce")
    if close.isna().any() or not close.map(lambda value: abs(value) != float("inf")).all():
        raise ValueError("Closing prices must contain only finite numeric values.")
    if (close <= 0).any():
        raise ValueError("Closing prices must be positive numbers.")
    result["SMA_20"] = close.rolling(window=20, min_periods=20).mean()
    result["EMA_20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()

    # RSI uses average gains and losses over the previous 14 sessions.
    change = close.diff()
    average_gain = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    average_loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    relative_strength = average_gain / average_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + relative_strength))
    # A no-loss run has RSI 100; a perfectly flat run is neutral at 50.
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    result["RSI"] = rsi.clip(0, 100)

    # MACD is the difference between 12- and 26-session exponential averages.
    ema_12 = close.ewm(span=12, adjust=False, min_periods=26).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    result["MACD"] = ema_12 - ema_26
    result["MACD_Signal"] = result["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    return result
