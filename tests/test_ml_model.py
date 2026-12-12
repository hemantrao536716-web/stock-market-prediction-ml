"""Model behavior tests; skipped when Scikit-learn is unavailable."""
import importlib.util
import unittest

import numpy as np
import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Scikit-learn is not installed")
class ModelTests(unittest.TestCase):
    def test_features_are_causal_when_future_rows_are_appended(self):
        from src.data_preprocessing import create_demo_data
        from src.ml_model import _feature_frame

        data = create_demo_data(260)
        cutoff = 200
        original = _feature_frame(data.iloc[:cutoff])
        extended = _feature_frame(data)
        columns = ["RSI", "MACD", "MACD_Signal", "SMA_20", "EMA_20",
                   "Return_1", "Return_5", "Return_20", "Volatility_20"]
        pd.testing.assert_frame_equal(original.iloc[-1:][columns], extended.iloc[cutoff - 1:cutoff][columns])

    def test_walk_forward_metrics_baseline_and_next_direction_prediction(self):
        from src.ml_model import train_direction_model, predict_next_direction

        rng = np.random.default_rng(21)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 260)))
        data = pd.DataFrame({"Close": close}, index=pd.bdate_range("2025-01-01", periods=len(close)))
        model, metrics, features = train_direction_model(data, n_splits=3)
        direction, probability = predict_next_direction(model, data, features)
        self.assertIn(direction, {"Up", "Down"})
        self.assertGreaterEqual(probability, 0.5)
        self.assertLessEqual(probability, 1.0)
        self.assertGreater(metrics["labeled_samples"], 100)
        self.assertLess(metrics["labeled_samples"], len(data))
        self.assertEqual(metrics["n_splits"], 3)
        self.assertLess(metrics["test_start"], metrics["test_end"])
        self.assertEqual(metrics["development_samples"] + metrics["test_samples"], metrics["labeled_samples"])
        self.assertEqual(metrics["validation_samples"], sum(fold["validation_rows"] for fold in metrics["validation_folds"]))
        self.assertTrue(all(fold["train_end"] < fold["validation_start"] for fold in metrics["validation_folds"]))
        for family in ("Random Forest", "Logistic Regression"):
            self.assertIn("validation_search", metrics["models"][family])
            self.assertIn(metrics["models"][family]["best_params"],
                          [{key: value for key, value in candidate.items()
                            if key not in {"validation_accuracy", "validation_f1"}}
                           for candidate in metrics["models"][family]["validation_search"]])
        self.assertEqual(sum(map(sum, metrics["random_forest"]["confusion_matrix"])), metrics["test_samples"])
        for model_metrics in (metrics["random_forest"], metrics["logistic_regression"], metrics["baseline"]):
            for key in ("accuracy", "precision", "recall", "f1"):
                self.assertGreaterEqual(model_metrics[key], 0.0)
                self.assertLessEqual(model_metrics[key], 1.0)


if __name__ == "__main__":
    unittest.main()
