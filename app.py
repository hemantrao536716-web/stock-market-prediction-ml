"""Streamlit dashboard for leakage-aware stock analysis and pattern recognition."""
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data_preprocessing import create_demo_data, download_stock_data, validate_price_data
from src.technical_indicators import add_technical_indicators
from src.ml_model import train_direction_model, predict_next_direction
from src.pattern_recognition import detect_chart_patterns
from src.hybrid_analysis import build_hybrid_analysis
from src.multi_stock_validation import DEFAULT_TICKERS, compare_stock_universe
from src.pattern_evaluation import (
    ANNOTATION_COLUMNS,
    PATTERN_TYPES,
    VALIDATION_LABELS,
    annotation_evaluation_readiness,
    export_annotations_csv,
    evaluate_pattern_annotations,
    load_annotation_store,
    load_test_annotation_prices,
    save_annotation,
    update_annotation_store,
    validate_pattern_annotations,
)

st.set_page_config(page_title="Hybrid Stock Analysis", page_icon="📈", layout="wide")
st.title("Machine Learning-Based Hybrid Technical Analysis and Pattern Recognition System")
st.caption("Final-year engineering project · Historical indicators, walk-forward model evaluation, and rule-based OHLC pattern candidates")

# Resolve project data from this file, not the shell's current working directory.
# Community Cloud runs Linux and may start the app from a different directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
ANNOTATION_STORE_PATH = DATA_DIR / "pattern_annotations.csv"
ANNOTATION_TEMPLATE_PATH = DATA_DIR / "pattern_annotations_template.csv"


@st.cache_data(ttl=3600)
def load_data(ticker: str, start: date, end: date) -> tuple[pd.DataFrame | None, str | None]:
    """Cache successes and failures to avoid retrying Yahoo on every rerun."""
    try:
        return download_stock_data(ticker, start=start, end=end), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=86400, show_spinner="Evaluating six stocks with chronological validation…")
def load_universe(start: date, end: date) -> pd.DataFrame:
    return compare_stock_universe(DEFAULT_TICKERS, start=start, end=end)


@st.cache_resource(show_spinner="Tuning and evaluating models on chronological folds…")
def evaluate_current(prices: pd.DataFrame):
    return train_direction_model(prices, n_splits=3)


def demo_data(rows=500, end=None):
    """Backwards-compatible wrapper for deterministic synthetic OHLCV data."""
    return create_demo_data(rows, end=end)


with st.sidebar:
    st.header("Data settings")
    ticker = st.selectbox("Stock ticker", DEFAULT_TICKERS + ["Other ticker"])
    if ticker == "Other ticker":
        ticker = st.text_input("Enter ticker", "NVDA").strip().upper() or "NVDA"
    today = date.today()
    selected_range = st.date_input("Historical date range",
                                   value=(today - timedelta(days=365 * 3), today),
                                   min_value=date(2000, 1, 1), max_value=today)
    use_demo = st.checkbox("Use built-in synthetic demo data", value=False, key="use_demo")
    st.subheader("Pattern rule settings")
    swing_window = st.slider("Swing confirmation window", 1, 5, 2)
    tolerance_pct = st.slider("Price tolerance (%)", 0.5, 8.0, 2.5, 0.5)
    min_swing_gap = st.slider("Minimum swing separation (sessions)", 3, 20, 5)

if not isinstance(selected_range, (tuple, list)) or len(selected_range) != 2:
    st.info("Choose both a start date and an end date to load stock history.")
    st.stop()
start_date, end_date = selected_range
if start_date >= end_date:
    st.error("The start date must be before the end date.")
    st.stop()

data_source = "Synthetic demo data"
data_note = "Generated locally. These prices are not real market history."
try:
    if use_demo:
        prices = demo_data(end=end_date)
    else:
        prices, download_error = load_data(ticker, start_date, end_date)
        if download_error:
            raise RuntimeError(download_error)
        data_source = "Yahoo Finance historical data"
        data_note = "Downloaded market data for the selected ticker and date range."
except Exception as exc:
    st.warning(f"Yahoo Finance data unavailable for {ticker}: {exc}. Switching to clearly labelled demo data.")
    prices = demo_data(end=end_date)
    data_source = "Synthetic demo data (online download unavailable)"
    data_note = "Generated locally; no real prices were substituted."

prices = validate_price_data(prices)
prices = prices.loc[(prices.index.date >= start_date) & (prices.index.date <= end_date)]
if prices.empty:
    st.error("No rows fall inside the selected dates. Choose a range covered by the selected source.")
    st.stop()
prices = add_technical_indicators(prices)
st.info(f"**Data source: {data_source}.** {data_note}")
st.caption(f"{ticker} · {prices.index[0].date()} to {prices.index[-1].date()} · {len(prices):,} sessions")

last = prices.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest close", f"{last['Close']:,.2f}")
c2.metric("RSI (14)", f"{last['RSI']:.1f}" if pd.notna(last["RSI"]) else "—")
c3.metric("MACD", f"{last['MACD']:.3f}" if pd.notna(last["MACD"]) else "—")
c4.metric("Source", "Demo" if data_source.startswith("Synthetic") else "Market")

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                    row_heights=[0.58, 0.20, 0.22],
                    subplot_titles=("Candlestick and moving averages", "RSI (14)", "MACD (12, 26, 9)"))
fig.add_trace(go.Candlestick(x=prices.index, open=prices.Open, high=prices.High,
                             low=prices.Low, close=prices.Close, name="OHLC"), row=1, col=1)
for col, label, color in (("SMA_20", "SMA 20", "#f0ad4e"), ("EMA_20", "EMA 20", "#26a69a")):
    fig.add_trace(go.Scatter(x=prices.index, y=prices[col], name=label, line={"color": color}), row=1, col=1)
fig.add_trace(go.Scatter(x=prices.index, y=prices.RSI, name="RSI", line={"color": "#7e57c2"}), row=2, col=1)
fig.add_hline(y=70, line_dash="dot", line_color="#d9534f", row=2, col=1)
fig.add_hline(y=30, line_dash="dot", line_color="#5cb85c", row=2, col=1)
histogram = prices.MACD - prices.MACD_Signal
fig.add_trace(go.Bar(x=prices.index, y=histogram, name="MACD histogram",
                     marker_color=np.where(histogram >= 0, "#26a69a", "#ef5350")), row=3, col=1)
fig.add_trace(go.Scatter(x=prices.index, y=prices.MACD, name="MACD", line={"color": "#1976d2"}), row=3, col=1)
fig.add_trace(go.Scatter(x=prices.index, y=prices.MACD_Signal, name="Signal", line={"color": "#ff9800"}), row=3, col=1)
fig.update_layout(height=850, xaxis_rangeslider_visible=False, legend_orientation="h",
                  title=f"{ticker} · {data_source}", margin={"t": 85, "b": 30})
fig.update_yaxes(title_text="Price", row=1, col=1)
fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
fig.update_yaxes(title_text="MACD", row=3, col=1)
st.plotly_chart(fig, width="stretch")

st.header("Machine learning evaluation")
try:
    patterns = []
    model, metrics, feature_columns = evaluate_current(prices)
    direction, confidence = predict_next_direction(model, prices, feature_columns)
    st.write(f"Next-session model estimate: **{direction}** · {confidence:.1%} class confidence · Selected family: **{metrics['selected_model']}**")
    st.caption(f"Walk-forward tuning on {metrics['n_splits']} expanding folds; final chronological holdout: {metrics['test_samples']} sessions ({metrics['test_start']} to {metrics['test_end']}).")
    metric_rows = []
    for name, result in metrics["models"].items():
        for split in ("validation", "test"):
            metric_rows.append({"Model": name, "Evaluation": "Walk-forward validation" if split == "validation" else "Final holdout",
                                **{key.title(): result[split][key] for key in ("accuracy", "precision", "recall", "f1")}})
    for split in ("validation", "test"):
        result = metrics["baseline_details"][split]
        metric_rows.append({"Model": "Majority baseline", "Evaluation": "Walk-forward validation" if split == "validation" else "Final holdout",
                            **{key.title(): result[key] for key in ("accuracy", "precision", "recall", "f1")}})
    st.dataframe(pd.DataFrame(metric_rows).style.format({key: "{:.1%}" for key in ("Accuracy", "Precision", "Recall", "F1")}), width="stretch", hide_index=True)
    if metrics["models"]["Random Forest"]["test"]["accuracy"] <= metrics["baseline_details"]["test"]["accuracy"]:
        st.warning("Random Forest did not outperform the majority baseline on the final holdout.")
    with st.expander("Final holdout details, model configuration, and validation folds"):
        for name, result in metrics["models"].items():
            st.markdown(f"**{name}** · validation selected configuration: `{result['best_params']}`")
            st.write(f"Final holdout classification report\n\n{result['test']['classification_report']}")
            st.write(f"Confusion matrix (actual Down/Up by predicted Down/Up): {result['test']['confusion_matrix']}")
        st.write("Fold ranges (training ends before validation starts)")
        st.dataframe(pd.DataFrame(metrics["validation_folds"]), width="stretch", hide_index=True)

    patterns = detect_chart_patterns(prices, window=swing_window,
                                     tolerance=tolerance_pct / 100,
                                     min_separation=min_swing_gap)
    analysis = build_hybrid_analysis(prices, direction, confidence, patterns, metrics["selected_model"])
    st.header("Hybrid analysis")
    st.write(f"**ML estimate:** {analysis['direction']} ({analysis['confidence']:.1%} class confidence), using {metrics['selected_model']}.")
    st.write("**Technical indicator context:**")
    st.dataframe(pd.DataFrame([analysis["indicator_signals"]]).T.rename(columns={0: "Current reading"}), width="stretch")
    st.write("**Pattern candidates:** formations are timestamped when they become identifiable; confirmed status requires the stated close/reaction rule.")
    if patterns:
        st.dataframe(pd.DataFrame([{"Pattern": p["name"], "Status": p["status"], "Detection date": p["date"],
                                    "Formation date": p["formed_date"], "Approx. level": p["price_level"],
                                    "Neckline": p.get("neckline"), "Touches": p.get("touches"),
                                    "Validation rule": p["validation"]} for p in patterns]), width="stretch", hide_index=True)
    else:
        st.write("No pattern passed the configured swing and confirmation rules in this history.")
    st.info(f"**Overall analysis summary:** {analysis['summary']}")
except ValueError as exc:
    st.warning(f"Model and hybrid analysis are unavailable for this history: {exc}")

st.header("Historical Pattern Annotation")
st.caption("Review detector candidates against real Yahoo Finance history. Every saved label requires an explicit human confirmation.")
annotation_ticker = st.selectbox("Annotation ticker", DEFAULT_TICKERS + ["Other ticker"], key="annotation_ticker")
if annotation_ticker == "Other ticker":
    annotation_ticker = st.text_input("Enter annotation ticker", "AAPL", key="annotation_other_ticker").strip().upper() or "AAPL"
annotation_dates = st.date_input(
    "Annotation historical date range", value=(start_date, end_date),
    min_value=date(2000, 1, 1), max_value=today, key="annotation_date_range",
)
annotation_prices = None
annotation_patterns = []
if isinstance(annotation_dates, (tuple, list)) and len(annotation_dates) == 2:
    annotation_start, annotation_end = annotation_dates
    if annotation_start >= annotation_end:
        st.error("The annotation start date must be before its end date.")
    else:
        try:
            # Annotation and evaluation always use real OHLC; the demo switch is not used here.
            downloaded, download_error = load_data(annotation_ticker, annotation_start, annotation_end)
            if download_error:
                raise RuntimeError(download_error)
            annotation_prices = add_technical_indicators(downloaded)
            annotation_patterns = detect_chart_patterns(
                annotation_prices, window=swing_window, tolerance=tolerance_pct / 100,
                min_separation=min_swing_gap,
            )
            st.info(f"Review source: Yahoo Finance · {annotation_ticker} · {len(annotation_prices):,} real sessions")
            if not annotation_patterns:
                st.write("No detector candidates passed the current rules in this date range. You can still review and edit saved annotations below.")
            for candidate_index, candidate in enumerate(annotation_patterns):
                title = f"{candidate['name']} · formed {pd.Timestamp(candidate['formed_date']).date()} · detected {pd.Timestamp(candidate['date']).date()}"
                with st.expander(title, expanded=candidate_index == 0):
                    cutoff = pd.Timestamp(candidate["date"])
                    visible = annotation_prices.loc[annotation_prices.index <= cutoff].tail(120)
                    review_fig = go.Figure(go.Candlestick(
                        x=visible.index, open=visible.Open, high=visible.High,
                        low=visible.Low, close=visible.Close, name="OHLC",
                    ))
                    for point in candidate.get("key_points", []):
                        point_date = pd.Timestamp(point["date"])
                        if visible.index.min() <= point_date <= visible.index.max():
                            review_fig.add_trace(go.Scatter(
                                x=[point_date], y=[point["price"]], mode="markers+text",
                                text=[point.get("role", "Swing")], textposition="top center",
                                marker={"size": 10}, name=point.get("role", "Swing"),
                            ))
                    level = candidate.get("neckline", candidate["price_level"])
                    review_fig.add_hline(y=level, line_dash="dash", annotation_text="Neckline / level")
                    review_fig.add_vline(x=cutoff, line_dash="dot", annotation_text="Detection date")
                    review_fig.update_layout(height=420, xaxis_rangeslider_visible=False,
                                             title=f"{annotation_ticker} review window through {cutoff.date()}")
                    st.plotly_chart(review_fig, width="stretch", key=f"review_chart_{candidate_index}")
                    st.write(f"Detected pattern: **{candidate['name']}** · Status: **{candidate['status']}** · Approximate level: **{candidate['price_level']:.2f}**")
                    st.caption(candidate["validation"])
                    with st.form(f"review_form_{candidate_index}"):
                        chosen_type = st.selectbox("Pattern category", PATTERN_TYPES,
                                                   index=PATTERN_TYPES.index(candidate["name"]),
                                                   key=f"category_{candidate_index}")
                        human_label = st.selectbox("Your review", VALIDATION_LABELS,
                                                   index=2, key=f"label_{candidate_index}")
                        split = st.selectbox("Evaluation partition", ("train", "validation", "test"),
                                             index=2, key=f"split_{candidate_index}")
                        notes = st.text_area("Review notes", key=f"notes_{candidate_index}")
                        confirmed = st.checkbox("I reviewed this chart and confirm this label", key=f"confirm_{candidate_index}")
                        submitted = st.form_submit_button("Save reviewed annotation")
                    if submitted:
                        if not confirmed:
                            st.error("Confirm the human review before saving.")
                        else:
                            row = {
                                "annotation_id": str(uuid4()), "ticker": annotation_ticker,
                                "pattern_type": chosen_type,
                                "start_date": candidate.get("start_date", candidate["formed_date"]),
                                "formation_date": candidate["formed_date"],
                                # Score with all bars through the date on which this
                                # candidate became detectable, never at a later cutoff.
                                "end_date": candidate["date"],
                                "price_level": candidate["price_level"],
                                "neckline": candidate.get("neckline", ""),
                                "confirmation_status": candidate["status"],
                                "validation_label": human_label, "split": split, "notes": notes,
                            }
                            try:
                                saved = save_annotation(ANNOTATION_STORE_PATH, row,
                                                        human_confirmed=True,
                                                        template_path=ANNOTATION_TEMPLATE_PATH)
                                st.success(f"Saved. {len(saved)} annotation(s) are now stored.")
                            except (ValueError, OSError) as exc:
                                st.error(f"Annotation was not saved: {exc}")
        except Exception as exc:
            st.warning(f"Real annotation data is unavailable for {annotation_ticker}: {exc}. No demo data is substituted.")

st.subheader("Review, edit, and export saved annotations")
annotation_path = ANNOTATION_STORE_PATH
template_path = ANNOTATION_TEMPLATE_PATH
try:
    saved_annotations = load_annotation_store(annotation_path, template_path)
    if not saved_annotations.empty:
        st.write(f"**{len(saved_annotations)}** saved manual annotations · "
                 f"{int(saved_annotations['validation_label'].isin(('Present', 'Absent')).sum())} reviewed labels · "
                 f"{int((saved_annotations['validation_label'] == 'Uncertain').sum())} uncertain reviews")
        edited_annotations = st.data_editor(
            saved_annotations, width="stretch", hide_index=True, num_rows="fixed",
            disabled=["annotation_id"], key="edit_saved_annotations",
            column_config={
                "pattern_type": st.column_config.SelectboxColumn("pattern_type", options=PATTERN_TYPES),
                "validation_label": st.column_config.SelectboxColumn("validation_label", options=VALIDATION_LABELS),
                "split": st.column_config.SelectboxColumn("split", options=("train", "validation", "test")),
            },
        )
        confirm_edits = st.checkbox("I reviewed and confirm these annotation edits", key="confirm_annotation_edits")
        if st.button("Save annotation edits", disabled=not confirm_edits, key="save_annotation_edits"):
            try:
                update_annotation_store(annotation_path, edited_annotations,
                                        human_confirmed=True, template_path=template_path)
                st.success("Annotation edits saved.")
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(f"Annotation edits were not saved: {exc}")
        st.download_button("Export saved annotations CSV", export_annotations_csv(saved_annotations),
                           file_name="pattern_annotations.csv", mime="text/csv")
    else:
        st.info("No saved annotations yet. The template remains blank until you review and save candidates.")
        st.download_button("Export blank annotation template", export_annotations_csv(saved_annotations),
                           file_name="pattern_annotations.csv", mime="text/csv")
except (ValueError, OSError) as exc:
    st.error(f"Saved annotations could not be loaded: {exc}")

st.header("Pattern Accuracy Evaluation")
st.caption(
    "Scores are based only on manually reviewed annotation CSV rows in the chronological test split. "
    "Automatically detected candidates are predictions, never ground-truth labels."
)
st.info("Only human-reviewed Present/Absent test labels are ground truth. Uncertain rows are excluded. Metrics are shown after at least 30 reviewed examples in each class.")
try:
    with open(ANNOTATION_TEMPLATE_PATH, "rb") as template_file:
        template_bytes = template_file.read()
    st.download_button(
        "Download manual annotation CSV template", template_bytes,
        file_name="pattern_annotations_template.csv", mime="text/csv",
    )
except OSError as exc:
    st.error(f"Could not open the annotation template: {exc}")

annotation_upload = st.file_uploader("Upload completed annotation CSV", type=["csv"], key="pattern_annotations")
try:
    annotations = (validate_pattern_annotations(pd.read_csv(annotation_upload, keep_default_na=False))
                   if annotation_upload is not None
                   else load_annotation_store(ANNOTATION_STORE_PATH, ANNOTATION_TEMPLATE_PATH))
    if not annotations.empty:
        labelled_test = annotations.loc[
            (annotations["split"] == "test")
            & annotations["validation_label"].isin(("Present", "Absent"))
        ]
        readiness = annotation_evaluation_readiness(annotations, split="test")
        st.write(f"Loaded **{len(annotations)}** manual annotation rows: "
                 f"**{readiness['positive_count']} Present**, **{readiness['negative_count']} Absent**, "
                 f"**{readiness['uncertain_count']} Uncertain** in the test split.")
        if labelled_test.empty:
            st.info("No manually reviewed Present/Absent test labels are available to score yet.")
        elif not readiness["ready"]:
            st.info(f"Reviewed samples are below the metric display gate ({readiness['minimum_per_class']} Present and "
                    f"{readiness['minimum_per_class']} Absent test labels). Current metrics are withheld; this is not a claim of accuracy.")
        elif st.button("Evaluate annotations against real Yahoo Finance OHLC", key="run_pattern_evaluation"):
            with st.spinner("Downloading real OHLC history for annotated test tickers (one retry per ticker)…"):
                real_prices, download_errors = load_test_annotation_prices(annotations, retries=1)
            available_tickers = set(real_prices)
            if download_errors:
                st.warning("Some real ticker histories were unavailable after one retry. "
                           "They are excluded from this partial evaluation; no demo prices are substituted.")
                st.dataframe(pd.DataFrame(
                    [{"Ticker": symbol, "Download status": "Unavailable", "Error": error}
                     for symbol, error in download_errors.items()]
                ), width="stretch", hide_index=True)
            evaluable = labelled_test.loc[labelled_test["ticker"].isin(available_tickers)]
            if evaluable.empty:
                st.error("No labelled test ticker had downloadable real OHLC data, so no pattern metrics were calculated.")
            else:
                evaluation = evaluate_pattern_annotations(
                    annotations.loc[annotations["ticker"].isin(available_tickers)],
                    real_prices, split="test",
                )
                st.caption(
                    f"Real data evaluated for {', '.join(sorted(available_tickers))}. "
                    f"Formation-date matching tolerance: {evaluation['date_tolerance_days']} calendar days. "
                    f"{evaluation['excluded_uncertain']} uncertain labels excluded."
                )
                overall = evaluation["overall"]
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Labelled patterns", evaluation["total_labelled_patterns"])
                k2.metric("Correctly detected", evaluation["correctly_detected"])
                k3.metric("Missed patterns", evaluation["missed_patterns"])
                k4.metric("False detections", evaluation["false_detections"])
                score_cols = st.columns(3)
                for column, key in zip(score_cols, ("precision", "recall", "f1")):
                    value = overall[key]
                    column.metric(key.title(), "N/A" if value is None else f"{value:.1%}")
                pattern_table = evaluation["by_pattern"].copy()
                pattern_table["confusion_matrix"] = pattern_table["confusion_matrix"].map(str)
                st.write("Pattern-wise test performance")
                st.dataframe(pattern_table, width="stretch", hide_index=True)
                st.write("Overall confusion matrix (rows: actual negative/positive; columns: detected negative/positive)")
                st.dataframe(pd.DataFrame(
                    overall["confusion_matrix"],
                    index=["Actual negative", "Actual positive"],
                    columns=["No detection", "Detection"],
                ))
                st.caption(
                    "True negatives count explicitly annotated Absent coverage windows with no detection. "
                    "Candidate-specific Absent reviews count unmatched detections as false positives. "
                    "This matrix is event/window based, not a per-day classifier matrix."
                )
                if not evaluation["eligible_detections"].empty:
                    with st.expander("Detections inside manually reviewed test windows"):
                        st.dataframe(evaluation["eligible_detections"], width="stretch", hide_index=True)
except (ValueError, TypeError, pd.errors.ParserError) as exc:
    st.error(f"Annotation CSV could not be validated: {exc}")

st.header("Six-stock model comparison")
st.caption("Each ticker is downloaded and evaluated independently. Unavailable symbols are shown as unavailable; demo data is never substituted in this comparison.")
if st.button("Run AAPL, MSFT, GOOGL, AMZN, RELIANCE.NS and TCS.NS comparison"):
    universe = load_universe(start_date, end_date)
    st.session_state["universe_comparison"] = universe
if "universe_comparison" in st.session_state:
    universe = st.session_state["universe_comparison"]
    st.dataframe(universe, width="stretch", hide_index=True)
    st.download_button("Download comparison CSV", universe.to_csv(index=False), "stock_model_comparison.csv", "text/csv")

st.caption("Educational project output. Pattern rules and model predictions are uncertain and do not imply Buy/Sell advice or guarantee future movements.")
