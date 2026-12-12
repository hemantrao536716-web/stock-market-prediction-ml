# Hybrid Stock Market Analysis and Prediction

## Introduction

This final-year engineering project combines historical stock data, standard technical indicators, chronological machine-learning evaluation, and transparent mathematical chart-pattern rules in a Streamlit dashboard. It is an educational analysis system. It does not give Buy/Sell advice or guarantee future prices.

## Problem statement

Daily stock histories are noisy and indicators or visual patterns can be misread. A useful demonstration should calculate those signals consistently, expose how pattern candidates are validated, and compare predictive models against a simple baseline on later data that was not used to select the models.

## Objectives

- Download historical OHLCV data for a user-selected ticker or use an explicitly labelled synthetic offline dataset.
- Calculate RSI, MACD, SMA, EMA, returns, and rolling volatility.
- Compare Random Forest and Logistic Regression with a training-fold majority baseline.
- Use chronological walk-forward validation for selection and a final later holdout for reporting.
- Detect double tops/bottoms, head-and-shoulders variants, and repeated support/resistance using swing rules and confirmation conditions.
- Present price, indicator, model, and pattern context in one interactive dashboard.
- Run a real-data comparison for AAPL, MSFT, GOOGL, AMZN, RELIANCE.NS, and TCS.NS while reporting download errors per ticker.

## Technologies

Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, and yfinance. Tests use Python's built-in `unittest` framework.

## System architecture

```text
Yahoo Finance ─┐
               ├─> data_preprocessing -> technical_indicators -> ml_model
Synthetic demo ┘                                      │
                                                     ├─> pattern_recognition
                                                     ├─> hybrid_analysis
                                                     └─> multi_stock_validation
                                                            │
                                                        Streamlit app
```

- `src/data_preprocessing.py`: Yahoo Finance downloads, OHLC validation, deterministic demo data.
- `src/technical_indicators.py`: RSI, MACD, SMA, and EMA.
- `src/ml_model.py`: causal feature construction, model validation, model selection, final holdout metrics, and next-session inference.
- `src/pattern_recognition.py`: swing-based formation candidates and repeated support/resistance levels.
- `src/pattern_evaluation.py`: human annotation CSV validation, real-price retries, and pattern precision/recall evaluation.
- `src/hybrid_analysis.py`: descriptive combination of model, indicator, and pattern readings.
- `src/multi_stock_validation.py`: independently downloads and evaluates the requested six-symbol universe; it never replaces a failed real download with synthetic prices.
- `app.py`: Streamlit controls, interactive chart, metrics, pattern table, and multi-stock comparison.
- `data/pattern_annotations_template.csv`: blank manual-label template. It intentionally contains no automatically generated ground truth.
- `data/pattern_annotations.csv`: created only after a reviewer saves an annotation; the template remains read-only.

## Machine-learning methodology

The target is next-session direction: whether the next available close is higher than the current close. The last row, which has no known next-session target, is excluded from training/evaluation. Features include RSI, MACD and its signal line, 20-session SMA/EMA, 1/5/20-session close returns, and 20-session return volatility. Each feature is computed using values available at that row; the Logistic Regression scaler is fitted inside each training fold.

The newest 20% of labeled observations is kept as a final chronological test block. The earlier development block is split into expanding chronological folds. A small documented grid compares technical-only versus expanded features, expanding versus 126-session training windows, class weighting, RF tree depth, and logistic regularization. Each model family’s configuration is selected on pooled validation-fold results; the test block is used only once for reporting. The majority baseline uses the majority class in the relevant past training data. Accuracy, precision, recall, F1, confusion matrices, and classification reports are reported. The next-session model is refit on all labels available after evaluation using the selected validation configuration.

The baseline is a required comparator. A model that does not outperform it remains reported as such; no accuracy is promised. Results can vary with ticker, date range, data revisions, package versions, and market regime.

## Technical analysis methodology

RSI uses 14-session average gains and losses; MACD uses 12- and 26-session EMAs with a 9-session signal EMA. The dashboard also plots 20-session SMA and EMA. The hybrid section reports simple descriptive contexts (such as close relative to a moving average or MACD relative to its signal). These summaries are not trade recommendations.

## Pattern recognition methodology

Patterns use strict local swing highs/lows, where a swing is only available after the configured number of later bars. Double tops and bottoms require two similarly priced pivots separated by a minimum number of sessions and a minimum intervening neckline depth/height. Head-and-shoulders patterns require three ordered swings, similar shoulders, a prominent head, and a sufficiently level neckline. A close beyond the neckline confirms the formation only after the final pivot is itself confirmed. Otherwise it is reported as unconfirmed with the rule still pending.

Support/resistance candidates cluster separated swing pivots within a configurable relative price tolerance. A level is confirmed only when the required number of its touches have each been followed by a minimum reaction. Detection dates record when the rule can be evaluated from the history provided; the formation date records the final formation swing/touch. `as_of` truncates all input before finding pivots or confirmations, preventing later bars from changing an earlier historical result. Rules reduce candidates but cannot eliminate false positives.

## Historical pattern annotation and accuracy evaluation

The detector does not create its own ground truth. In the **Historical Pattern Annotation** dashboard section, choose a ticker and historical date range. For every detector candidate, the app shows real Yahoo Finance OHLC in a candlestick window ending on the detection date, marks swing points, and draws the neckline or level. Reviewers select a pattern category, `Present`, `Absent`, or `Uncertain`, an evaluation split, and optional notes. Saving requires explicit human confirmation. Automatic candidates are never saved or labelled by default.

Reviewed rows append to `data/pattern_annotations.csv`, preserving previous annotations. IDs are unique, duplicate ticker/category/formation events are rejected, and the blank template is never overwritten. Existing rows can be edited in the dashboard after a second confirmation; editing cannot silently add or remove rows. The saved CSV can be downloaded. For an `Absent` label, a populated formation date records a reviewed false candidate; a blank formation date records a reviewed negative coverage window.

The Pattern Accuracy Evaluation section defaults to saved manual annotations and also accepts an uploaded CSV as read-only input. The evaluator downloads real history for each test ticker, retries a failed download once, reports unavailable tickers, and never substitutes demo data. Metrics are displayed only after the test split contains at least 30 manually reviewed `Present` and 30 `Absent` rows. This is a minimum UI gate, not a guarantee of statistical reliability; `Uncertain` labels are excluded.

CSV columns:

- `annotation_id`: unique human-readable row ID.
- `ticker`, `pattern_type`: ticker and one of Double Top, Double Bottom, Head and Shoulders, Inverse Head and Shoulders, Support, or Resistance.
- `start_date`, `formation_date`, `end_date`: reviewed interval and manually identified formation date. For an Absent row, a populated formation date means a reviewed false candidate; a blank formation date means a fully reviewed negative coverage window.
- `price_level`, `neckline`: manually reviewed approximate levels. Present rows require a positive price_level; neckline may be blank if not applicable.
- `confirmation_status`: Confirmed or Unconfirmed for candidate events.
- `validation_label`: Present, Absent, or Uncertain. Uncertain rows remain in the CSV for audit but are excluded from metrics.
- `split`: train, validation, or test. Labelled windows must be chronological and non-overlapping per ticker. Only the final test split is scored.
- `notes`: optional annotation evidence or reviewer notes.

For a Present event, a prediction matches when ticker and category match and the detector's formation date is within the configured seven calendar-day tolerance of the manual formation date. Each annotation window is evaluated with OHLC truncated at its end_date; a later breakout cannot confirm an earlier prediction. Predictions outside manually reviewed test windows are not counted because their true labels are unknown. False positives include unmatched detections in reviewed windows and candidate-specific Absent reviews; missed patterns are unmatched Present rows. The displayed matrix is `[[TN, FP], [FN, TP]]`. TN counts only explicit Absent coverage windows with no detection, so it is a window/event summary rather than a conventional per-day confusion matrix.

No completed manual annotation CSV is included in this repository. Therefore, no empirical pattern precision, recall, F1, or accuracy result is currently available. The empty template and unit tests verify workflow mechanics only; they do not measure real-world detector accuracy. Avoid claims of accuracy until a representative, independently reviewed final test set has been labelled.

## Run on Windows 11 with VS Code

Open this project folder in VS Code, open **Terminal > New Terminal**, and run from the project root:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation, select `.venv\Scripts\python.exe` as the VS Code interpreter and run commands through it, for example:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`). Choose **Use built-in synthetic demo data** when offline. The six-stock comparison is initiated by its button and can take a few minutes because each available ticker is independently evaluated.

Run checks from the project root:

```powershell
python -m unittest discover -v
python -m compileall -q app.py src tests
python -m pip check
```

## Streamlit Community Cloud deployment

The Community Cloud default Python runtime is **3.12**. Choose Python 3.12 in the app's **Advanced settings** during creation; Community Cloud does not use this project's Windows `.venv` to build the hosted environment. Python selection is managed in the Streamlit Cloud UI, so a `runtime.txt` is not used here. See the official [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

Manual deployment steps (this project has not been uploaded or deployed):

1. Review `git status` and confirm no private annotation CSV or credentials are staged. `.venv/`, `.env*`, `.streamlit/secrets.toml`, and the locally saved `data/pattern_annotations.csv` are ignored.
2. Create a GitHub repository and push the project yourself. Include `app.py`, `requirements.txt`, `src/`, and the required `data/` files. Do not upload `.venv/`.
3. At [share.streamlit.io](https://share.streamlit.io/), create an app from that repository and select the branch and `app.py` as the entrypoint.
4. In **Advanced settings**, select Python 3.12. No API secret is required for the current Yahoo Finance or synthetic demo features.
5. Deploy, then check the hosted app in both real-data and **Use built-in synthetic demo data** modes. Yahoo Finance access depends on the hosted network and may fail; the dashboard then clearly switches the main analysis to synthetic data. Annotation review/evaluation intentionally requires real OHLC.

The app resolves its `data/` paths relative to `app.py`, so it does not depend on a Windows working directory. Community Cloud's application filesystem is not durable storage: download/export reviewed annotations regularly. For long-lived shared annotations, add a durable database or storage service before relying on the hosted CSV across restarts.

Local verification in this workspace uses Python 3.14.10; Python 3.12 is not installed locally. The dependency ranges support Python 3.12 and the app is separately selectable at deployment, but final Python 3.12 runtime verification must happen in Community Cloud or a local Python 3.12 environment.

## Current limitations

- Pattern thresholds are transparent heuristics; price tolerance and pivot settings affect detections, and historical charts can contain false candidates.
- Pattern evaluation remains pending manual labels. Annotators should work independently from generated detections where practical, document evidence, and reserve the newest chronological segment for final testing. The current system reports metrics but does not train or tune pattern rules on the labelled data.
- Reported model metrics are historical estimates, not evidence of future predictive value. The model currently uses daily bars and does not model transaction costs, corporate actions beyond Yahoo's adjusted prices, or portfolio risk.
- The six-stock comparison needs a network connection and valid Yahoo Finance symbols; failed tickers are shown as unavailable.
- The app falls back to clearly labelled synthetic data if the selected real-data download fails. Synthetic rows must not be used as evidence of real-market performance.
- Saved model artifacts, a formal trading-strategy backtest, and visual/image-based pattern recognition are not implemented.
- `data/` and `models/` are reserved directories; the app does not persist raw downloads or trained estimators there.
