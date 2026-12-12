"""Leakage-aware feature engineering, model selection, and final holdout testing."""
from itertools import product
import inspect

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TECHNICAL_FEATURES = ["RSI", "MACD", "MACD_Signal", "SMA_20", "EMA_20"]
RETURN_FEATURES = ["Return_1", "Return_5", "Return_20", "Volatility_20"]
FEATURE_COLUMNS = TECHNICAL_FEATURES  # Backward-compatible public default.
FEATURE_SETS = {"Technical indicators": TECHNICAL_FEATURES,
                "Indicators + returns/volatility": TECHNICAL_FEATURES + RETURN_FEATURES}
MODEL_NAMES = ("Random Forest", "Logistic Regression")


def _feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Build causal features; every column uses only data at or before its row."""
    from src.technical_indicators import add_technical_indicators

    if not isinstance(data, pd.DataFrame) or "Close" not in data.columns:
        raise ValueError("Model input must be a DataFrame with a 'Close' column.")
    ordered = data.sort_index() if not data.index.is_monotonic_increasing else data
    enriched = ordered if all(column in ordered for column in TECHNICAL_FEATURES) else add_technical_indicators(ordered)
    close = pd.to_numeric(enriched["Close"], errors="coerce")
    daily_returns = close.pct_change(fill_method=None)
    result = enriched.copy()
    result["Return_1"] = daily_returns
    result["Return_5"] = close.pct_change(5, fill_method=None)
    result["Return_20"] = close.pct_change(20, fill_method=None)
    result["Volatility_20"] = daily_returns.rolling(20, min_periods=20).std()
    return result


def _calculate_metrics(actual, predicted) -> dict:
    """Return fixed-label binary metrics so every model uses the same class order."""
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            actual, predicted, labels=[0, 1], target_names=["Down", "Up"], zero_division=0
        ),
    }


def _model_configs(family: str) -> list[dict]:
    """Small, explicit grids; candidates are selected only on training CV folds."""
    configs = []
    windows = (None, 126)  # expanding history versus roughly six months of sessions
    weights = (None, "balanced")
    if family == "Random Forest":
        for feature_set, depth, class_weight, window in product(
            FEATURE_SETS, (3, 5), weights, windows
        ):
            configs.append({
                "feature_set": feature_set, "max_depth": depth,
                "min_samples_leaf": 3, "class_weight": class_weight,
                "window_size": window, "n_estimators": 100,
            })
    elif family == "Logistic Regression":
        for feature_set, c_value, class_weight, window in product(
            FEATURE_SETS, (0.1, 1.0), weights, windows
        ):
            configs.append({
                "feature_set": feature_set, "C": c_value,
                "class_weight": class_weight, "window_size": window,
                "max_iter": 2000,
            })
    else:
        raise ValueError(f"Unsupported model family: {family}")
    return configs


def _make_estimator(family: str, config: dict):
    if family == "Random Forest":
        return RandomForestClassifier(
            n_estimators=config["n_estimators"], max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"], class_weight=config["class_weight"],
            random_state=42, n_jobs=1,
        )
    # Scaling is fit inside each fold by the pipeline, avoiding validation leakage.
    logistic_options = {"class_weight": config["class_weight"], "max_iter": config["max_iter"],
                        "random_state": 42}
    # Scikit-learn 1.10 deprecates C in favor of alpha=1/C; support older versions too.
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        logistic_options["alpha"] = 1 / config["C"]
    else:
        logistic_options["C"] = config["C"]
    return make_pipeline(StandardScaler(), LogisticRegression(**logistic_options))


def _windowed(train: pd.DataFrame, window_size):
    return train if window_size is None else train.tail(window_size)


def _labeled_frame(data: pd.DataFrame) -> pd.DataFrame:
    enriched = _feature_frame(data)
    next_close = enriched["Close"].shift(-1)
    frame = enriched[TECHNICAL_FEATURES + RETURN_FEATURES].copy()
    # The final row has no known next-session label and is never a training sample.
    frame["Target"] = (next_close > enriched["Close"]).astype("int8")
    frame = frame.loc[next_close.notna()].dropna()
    return frame


def evaluate_model_suite(data: pd.DataFrame, n_splits: int = 3,
                         final_test_fraction: float = 0.20) -> dict:
    """Tune on expanding training/validation folds, then score a final time holdout.

    The newest ``final_test_fraction`` rows are untouched until each model family and
    configuration is selected from earlier walk-forward validation folds. Reported
    final-test metrics never choose features, training windows, or hyperparameters.
    """
    if not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("Walk-forward validation needs at least two splits.")
    if not 0.1 <= final_test_fraction <= 0.4:
        raise ValueError("Final test fraction must be between 0.10 and 0.40.")
    frame = _labeled_frame(data)
    if len(frame) < 120:
        raise ValueError("At least 120 labeled rows are required for validation and a final test block.")
    split_at = int(len(frame) * (1 - final_test_fraction))
    development, final_test = frame.iloc[:split_at], frame.iloc[split_at:]
    if len(development) < max(60, n_splits * 15) or final_test.empty:
        raise ValueError("Not enough history for the selected walk-forward and final holdout sizes.")

    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds = list(splitter.split(development))
    fold_dates = []
    for fold_num, (train_i, valid_i) in enumerate(folds, start=1):
        train, valid = development.iloc[train_i], development.iloc[valid_i]
        if train["Target"].nunique() < 2:
            raise ValueError(f"Validation fold {fold_num} contains only one training class.")
        fold_dates.append({
            "fold": fold_num, "train_start": str(train.index[0]), "train_end": str(train.index[-1]),
            "validation_start": str(valid.index[0]), "validation_end": str(valid.index[-1]),
            "train_rows": len(train), "validation_rows": len(valid),
        })

    # Majority baseline is also walk-forward and uses only each fold's past labels.
    validation_actual, baseline_validation = [], []
    for train_i, valid_i in folds:
        train, valid = development.iloc[train_i], development.iloc[valid_i]
        majority = int(train["Target"].mode().iloc[0])
        validation_actual.extend(valid["Target"].astype(int).tolist())
        baseline_validation.extend([majority] * len(valid))
    baseline_val_metrics = _calculate_metrics(validation_actual, baseline_validation)
    baseline_test_class = int(development["Target"].mode().iloc[0])
    baseline_test_metrics = _calculate_metrics(
        final_test["Target"].astype(int), [baseline_test_class] * len(final_test)
    )

    selected = {}
    model_results = {}
    for family in MODEL_NAMES:
        scored_configs = []
        for config in _model_configs(family):
            actual, predicted = [], []
            feature_columns = FEATURE_SETS[config["feature_set"]]
            for train_i, valid_i in folds:
                train, valid = development.iloc[train_i], development.iloc[valid_i]
                train = _windowed(train, config["window_size"])
                estimator = _make_estimator(family, config)
                estimator.fit(train[feature_columns], train["Target"])
                predicted.extend(estimator.predict(valid[feature_columns]).astype(int).tolist())
                actual.extend(valid["Target"].astype(int).tolist())
            validation_metrics = _calculate_metrics(actual, predicted)
            scored_configs.append((validation_metrics, config))
        # Selection uses validation accuracy, then F1 as a deterministic tie-break.
        best_validation, best_config = max(
            scored_configs, key=lambda result: (result[0]["accuracy"], result[0]["f1"])
        )
        selected[family] = best_config
        estimator = _make_estimator(family, best_config)
        model_training = _windowed(development, best_config["window_size"])
        estimator.fit(model_training[FEATURE_SETS[best_config["feature_set"]]], model_training["Target"])
        test_predictions = estimator.predict(final_test[FEATURE_SETS[best_config["feature_set"]]]).astype(int)
        model_results[family] = {
            "validation": best_validation,
            "test": _calculate_metrics(final_test["Target"].astype(int), test_predictions),
            "best_params": dict(best_config),
            "validation_search": [
                {**config, "validation_accuracy": score["accuracy"], "validation_f1": score["f1"]}
                for score, config in scored_configs
            ],
        }

    # Choose the deployable family using only validation results, never final-test scores.
    selected_model = max(MODEL_NAMES, key=lambda name: (
        model_results[name]["validation"]["accuracy"], model_results[name]["validation"]["f1"]
    ))
    baseline_result = {"validation": baseline_val_metrics, "test": baseline_test_metrics,
                       "test_class": "Up" if baseline_test_class else "Down"}
    rf_test = model_results["Random Forest"]["test"]
    return {
        # Legacy aliases remain available for existing callers/tests.
        **rf_test,
        "random_forest": rf_test,
        "logistic_regression": model_results["Logistic Regression"]["test"],
        "baseline": baseline_test_metrics,
        "models": model_results,
        "baseline_details": baseline_result,
        "selected_model": selected_model,
        "selected_params": dict(selected[selected_model]),
        "selected_validation_metrics": model_results[selected_model]["validation"],
        "validation_folds": fold_dates,
        "n_splits": n_splits,
        "development_samples": int(len(development)),
        "validation_samples": int(len(validation_actual)),
        "test_samples": int(len(final_test)),
        "test_start": str(final_test.index[0]), "test_end": str(final_test.index[-1]),
        "labeled_samples": int(len(frame)),
        "development_up_fraction": float(development["Target"].mean()),
        "test_up_fraction": float(final_test["Target"].mean()),
        "feature_sets": {name: list(columns) for name, columns in FEATURE_SETS.items()},
    }


def train_direction_model(data: pd.DataFrame, n_splits: int = 3):
    """Tune on walk-forward validation, score final holdout, then fit for prediction.

    The returned model is trained on all known labels only after final metrics have
    been recorded. It predicts the next unseen session and does not change test scores.
    """
    metrics = evaluate_model_suite(data, n_splits=n_splits)
    enriched = _feature_frame(data)
    full_training = _labeled_frame(enriched)
    family = metrics["selected_model"]
    config = metrics["selected_params"]
    feature_columns = FEATURE_SETS[config["feature_set"]]
    training = _windowed(full_training, config["window_size"])
    if training["Target"].nunique() < 2:
        raise ValueError("Training history must contain both Up and Down labels.")
    final_model = _make_estimator(family, config)
    final_model.fit(training[feature_columns], training["Target"])
    return final_model, metrics, feature_columns


def predict_next_direction(model, data: pd.DataFrame, feature_columns=FEATURE_COLUMNS):
    """Return the predicted direction and class confidence for the latest row."""
    enriched = _feature_frame(data)
    latest = enriched[feature_columns].dropna().tail(1)
    if latest.empty:
        raise ValueError("Not enough recent history to calculate prediction features.")
    class_positions = list(model.classes_)
    if 1 not in class_positions:
        raise ValueError("The fitted model has no Up class; provide history with both directions.")
    probability_up = float(model.predict_proba(latest)[0][class_positions.index(1)])
    label = "Up" if probability_up >= 0.5 else "Down"
    confidence = probability_up if label == "Up" else 1 - probability_up
    return label, confidence
