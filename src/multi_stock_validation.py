"""Real-data walk-forward comparison across a requested ticker universe."""
import pandas as pd

from src.data_preprocessing import download_stock_data
from src.ml_model import evaluate_model_suite

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "RELIANCE.NS", "TCS.NS"]


def compare_stock_universe(tickers=DEFAULT_TICKERS, start=None, end=None,
                           evaluator=None) -> pd.DataFrame:
    """Return one row per ticker/model; missing downloads are retained as errors.

    This function never substitutes demo prices: each requested symbol is either
    evaluated on its downloaded Yahoo Finance history or reported unavailable.
    """
    evaluator = evaluator or evaluate_model_suite
    rows = []
    for ticker in tickers:
        try:
            prices = download_stock_data(ticker, start=start, end=end)
            metrics = evaluator(prices)
            start_date = str(prices.index[0].date())
            end_date = str(prices.index[-1].date())
            common = {
                "ticker": ticker, "status": "Evaluated on Yahoo Finance data",
                "history_rows": len(prices), "history_start": start_date, "history_end": end_date,
                "development_rows": metrics["development_samples"],
                "validation_rows": metrics["validation_samples"], "final_test_rows": metrics["test_samples"],
                "final_test_start": metrics["test_start"], "final_test_end": metrics["test_end"],
                "validation_selected_family": metrics["selected_model"],
            }
            for model_name, model_result in metrics["models"].items():
                rows.append({**common, "model": model_name,
                             **{f"{key}_{split}": value for split in ("validation", "test")
                                for key, value in model_result[split].items()
                                if key in {"accuracy", "precision", "recall", "f1", "confusion_matrix"}},
                             "selected_config": str(model_result["best_params"])})
            baseline = metrics["baseline_details"]
            rows.append({**common, "model": "Majority baseline",
                         **{f"{key}_{split}": value for split in ("validation", "test")
                            for key, value in baseline[split].items()
                            if key in {"accuracy", "precision", "recall", "f1", "confusion_matrix"}},
                         "selected_config": f"Training-fold majority; test class={baseline['test_class']}"})
        except Exception as exc:  # keep one ticker's data problem from hiding other results
            rows.append({"ticker": ticker, "status": "Unavailable", "error": f"{type(exc).__name__}: {exc}",
                         "model": "Not evaluated"})
    return pd.DataFrame(rows)
