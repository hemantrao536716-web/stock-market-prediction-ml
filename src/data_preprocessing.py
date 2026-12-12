"""Download, generate, and validate stock price data."""
import pandas as pd
import numpy as np


def create_demo_data(rows: int = 500, end=None) -> pd.DataFrame:
    """Generate deterministic, clearly synthetic OHLCV data for offline demos."""
    if not isinstance(rows, int) or rows < 60:
        raise ValueError("Demo data needs at least 60 rows for indicator and model examples.")
    rng = np.random.default_rng(7)
    # Let demos align with the selected range so offline mode also works for
    # historical date selections. The price values remain synthetic and fixed.
    last_date = pd.Timestamp.today().normalize() if end is None else pd.Timestamp(end).normalize()
    dates = pd.bdate_range(end=last_date, periods=rows)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, rows)))
    opening = close * (1 + rng.normal(0, 0.002, rows))
    return pd.DataFrame({"Open": opening, "High": np.maximum(opening, close) * 1.01,
                         "Low": np.minimum(opening, close) * 0.99, "Close": close,
                         "Volume": rng.integers(100_000, 2_000_000, rows)}, index=dates)


def download_stock_data(ticker: str, period: str = "2y", start=None, end=None) -> pd.DataFrame:
    """Download OHLCV history for a period or inclusive date range."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed. Install requirements.txt or use demo data.") from exc
    ticker = str(ticker).strip().upper()
    if not ticker:
        raise ValueError("Enter a stock ticker symbol.")
    if (start is None) != (end is None):
        raise ValueError("Provide both range start and end dates, or neither.")
    if start is None and period not in {"1y", "2y", "5y"}:
        raise ValueError("Choose a supported history period (1y, 2y, or 5y).")
    if start is not None:
        start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
        if start_date >= end_date:
            raise ValueError("The range start date must be before the end date.")
    try:
        if start is None:
            data = yf.download(ticker, period=period, auto_adjust=True, progress=False, timeout=15)
        else:
            # yfinance treats end as exclusive, so add one day to include the selected end.
            data = yf.download(ticker, start=start_date.strftime("%Y-%m-%d"),
                               end=(end_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                               auto_adjust=True, progress=False, timeout=15)
    except Exception as exc:
        raise RuntimeError(f"Could not download {ticker} price data: {exc}") from exc
    # Recent yfinance versions may return a MultiIndex, even for one ticker.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if data.empty:
        raise ValueError(f"No price data returned for ticker '{ticker}'. Check the symbol or connection.")
    data.index = pd.to_datetime(data.index)
    data.index.name = "Date"
    return validate_price_data(data)


def validate_price_data(data: pd.DataFrame) -> pd.DataFrame:
    """Ensure the required price columns exist and contain usable values."""
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Price data must be a non-empty pandas DataFrame.")
    result = data.copy()
    # Normalize column names to make input from different sources easier to use.
    result.columns = [str(column).title() for column in result.columns]
    if "Close" not in result.columns:
        raise ValueError("Price data must include a 'Close' column.")
    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    numeric_columns = [column for column in ("Open", "High", "Low", "Close", "Volume") if column in result]
    result[numeric_columns] = result[numeric_columns].replace([float("inf"), float("-inf")], pd.NA)
    # Remove incomplete price rows, while allowing optional columns to be absent.
    result = result.dropna(subset=numeric_columns).sort_index()
    if len(result) < 2:
        raise ValueError("At least two valid closing prices are required.")
    if (result["Close"] <= 0).any():
        raise ValueError("Closing prices must be positive numbers.")
    for column in ("Open", "High", "Low"):
        if column in result and (result[column] <= 0).any():
            raise ValueError(f"{column} prices must be positive numbers.")
    if "Volume" in result and (result["Volume"] < 0).any():
        raise ValueError("Volume values cannot be negative.")
    if all(column in result for column in ("High", "Low")) and (result["High"] < result["Low"]).any():
        raise ValueError("Each day's high price must be greater than or equal to its low price.")
    if all(column in result for column in ("Open", "High", "Low", "Close")):
        invalid_range = (result["High"] < result[["Open", "Close"]].max(axis=1)) | (
            result["Low"] > result[["Open", "Close"]].min(axis=1))
        if invalid_range.any():
            raise ValueError("Open and close prices must fall between each day's low and high.")
    return result
