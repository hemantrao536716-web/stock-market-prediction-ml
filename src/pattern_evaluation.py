"""Manual annotation CSV validation and historical detector evaluation.

Automatic detections are predictions only. Only human-labelled rows in the
chronological test partition are used as ground truth for reported metrics.
"""
from pathlib import Path
import os
import tempfile
import time

import numpy as np
import pandas as pd

from src.pattern_recognition import detect_chart_patterns
from src.data_preprocessing import download_stock_data

PATTERN_TYPES = (
    "Double Top", "Double Bottom", "Head and Shoulders",
    "Inverse Head and Shoulders", "Support", "Resistance",
)
VALIDATION_LABELS = ("Present", "Absent", "Uncertain")
SPLITS = ("train", "validation", "test")
ANNOTATION_COLUMNS = (
    "annotation_id", "ticker", "pattern_type", "start_date", "formation_date",
    "end_date", "price_level", "neckline", "confirmation_status",
    "validation_label", "split", "notes",
)
MIN_EVALUATION_PER_CLASS = 30


def create_annotation_template(path) -> Path:
    """Create a headers-only CSV; no automatic pattern is treated as truth."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing annotation file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=ANNOTATION_COLUMNS).to_csv(target, index=False)
    return target


def load_annotation_store(path, template_path=None) -> pd.DataFrame:
    """Load saved human annotations, or the blank template when none are saved."""
    store = Path(path)
    if store.exists():
        return validate_pattern_annotations(store)
    if template_path is not None and Path(template_path).exists():
        return validate_pattern_annotations(template_path)
    return pd.DataFrame(columns=ANNOTATION_COLUMNS)


def _write_annotation_store(path, frame):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    validated = validate_pattern_annotations(frame)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", suffix=".tmp",
        prefix=f".{target.stem}_", dir=target.parent, delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            validated.to_csv(handle, index=False, date_format="%Y-%m-%d")
        os.replace(temp_path, target)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return validated


def save_annotation(path, row, human_confirmed=False, template_path=None) -> pd.DataFrame:
    """Append one explicitly human-confirmed annotation without losing saved rows."""
    if not human_confirmed:
        raise ValueError("A human review confirmation is required before saving an annotation.")
    target = Path(path)
    if template_path is not None and target.resolve() == Path(template_path).resolve():
        raise ValueError("The annotation template is read-only; save to a separate annotation CSV.")
    existing = load_annotation_store(target, template_path)
    new_row = pd.DataFrame([{column: row.get(column, "") for column in ANNOTATION_COLUMNS}])
    if "annotation_id" in existing and row.get("annotation_id") in set(existing["annotation_id"]):
        raise ValueError(f"Duplicate annotation_id: {row.get('annotation_id')}")
    combined = pd.concat([existing, new_row], ignore_index=True)
    return _write_annotation_store(target, combined)


def update_annotation_store(path, edited_rows, human_confirmed=False,
                            template_path=None) -> pd.DataFrame:
    """Save edits to existing rows while forbidding silent additions/deletions."""
    if not human_confirmed:
        raise ValueError("A human review confirmation is required before saving annotation edits.")
    target = Path(path)
    if template_path is not None and target.resolve() == Path(template_path).resolve():
        raise ValueError("The annotation template is read-only; save to a separate annotation CSV.")
    existing = load_annotation_store(target, template_path)
    edited = validate_pattern_annotations(edited_rows)
    if set(edited["annotation_id"]) != set(existing["annotation_id"]):
        raise ValueError("Editing must preserve every existing annotation_id; add new rows through candidate review.")
    return _write_annotation_store(target, edited)


def annotation_evaluation_readiness(annotations, split="test",
                                   minimum_per_class=MIN_EVALUATION_PER_CLASS) -> dict:
    """Report the reviewed class counts required before dashboard metrics are shown."""
    if minimum_per_class < 1:
        raise ValueError("minimum_per_class must be positive.")
    frame = validate_pattern_annotations(annotations)
    selected = frame.loc[frame["split"] == split]
    positives = int((selected["validation_label"] == "Present").sum())
    negatives = int((selected["validation_label"] == "Absent").sum())
    uncertain = int((selected["validation_label"] == "Uncertain").sum())
    return {
        "split": split, "positive_count": positives, "negative_count": negatives,
        "uncertain_count": uncertain, "minimum_per_class": minimum_per_class,
        "ready": positives >= minimum_per_class and negatives >= minimum_per_class,
    }


def export_annotations_csv(annotations) -> str:
    """Serialize validated annotations for a download or a local CSV export."""
    return validate_pattern_annotations(annotations).to_csv(index=False, date_format="%Y-%m-%d")


def load_test_annotation_prices(annotations, retries=1, pause_seconds=0.5,
                               downloader=None):
    """Download real OHLC for labelled test tickers, retrying transient failures once.

    A year of pre-window history is included so swing patterns near the beginning
    of an annotation interval have enough left context. No demo data is substituted.
    Returns (prices_by_ticker, errors_by_ticker); callers may report partial coverage.
    """
    if not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a non-negative integer.")
    downloader = downloader or download_stock_data
    frame = validate_pattern_annotations(annotations)
    test_rows = frame.loc[(frame["split"] == "test")
                          & frame["validation_label"].isin(("Present", "Absent"))]
    prices_by_ticker, errors = {}, {}
    for ticker, rows in test_rows.groupby("ticker"):
        start = rows["start_date"].min() - pd.Timedelta(days=365)
        end = rows["end_date"].max()
        last_error = None
        for attempt in range(retries + 1):
            try:
                prices_by_ticker[ticker] = downloader(
                    ticker, start=start.date(), end=end.date()
                )
                last_error = None
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < retries and pause_seconds > 0:
                    time.sleep(pause_seconds)
        if last_error is not None:
            errors[ticker] = last_error
    return prices_by_ticker, errors


def _has_value(value) -> bool:
    return not pd.isna(value) and str(value).strip() != ""


def validate_pattern_annotations(source) -> pd.DataFrame:
    """Load and validate the manual annotation workflow CSV or DataFrame."""
    if isinstance(source, (str, Path)):
        try:
            frame = pd.read_csv(source, keep_default_na=False)
        except pd.errors.EmptyDataError:
            frame = pd.DataFrame(columns=ANNOTATION_COLUMNS)
    elif isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        raise TypeError("Annotations must be a CSV path or pandas DataFrame.")
    missing = [column for column in ANNOTATION_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Annotation data is missing required columns: {', '.join(missing)}")
    frame = frame.loc[:, ANNOTATION_COLUMNS].copy()
    frame = frame.loc[~frame.apply(lambda row: all(not _has_value(v) for v in row), axis=1)].copy()
    if frame.empty:
        return frame.reset_index(drop=True)

    for column in ("annotation_id", "ticker", "pattern_type", "confirmation_status",
                   "validation_label", "split", "notes"):
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame["ticker"] = frame["ticker"].str.upper()
    for column in ("start_date", "formation_date", "end_date"):
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    for column in ("price_level", "neckline"):
        frame[column] = pd.to_numeric(frame[column].replace("", np.nan), errors="coerce")

    if frame["annotation_id"].eq("").any() or frame["annotation_id"].duplicated().any():
        raise ValueError("Every annotation needs a unique, non-empty annotation_id.")
    if frame["ticker"].eq("").any():
        raise ValueError("Every annotation needs a stock ticker.")
    invalid_types = sorted(set(frame["pattern_type"]) - set(PATTERN_TYPES))
    if invalid_types:
        raise ValueError(f"Invalid pattern_type value(s): {', '.join(invalid_types)}")
    invalid_labels = sorted(set(frame["validation_label"]) - set(VALIDATION_LABELS))
    if invalid_labels:
        raise ValueError(f"Invalid validation_label value(s): {', '.join(invalid_labels)}")
    invalid_splits = sorted(set(frame["split"]) - set(SPLITS))
    if invalid_splits:
        raise ValueError(f"Invalid split value(s): {', '.join(invalid_splits)}")

    labelled = frame["validation_label"].isin(("Present", "Absent"))
    if (frame.loc[labelled, "split"] == "").any():
        raise ValueError("Labelled rows need split=train, validation, or test.")
    if (frame.loc[labelled, "start_date"].isna() | frame.loc[labelled, "end_date"].isna()).any():
        raise ValueError("Labelled rows need valid start_date and end_date values.")
    if (frame.loc[labelled, "start_date"] > frame.loc[labelled, "end_date"]).any():
        raise ValueError("start_date must be on or before end_date.")

    positive = frame["validation_label"].eq("Present")
    labelled_event = frame["validation_label"].isin(("Present", "Absent")) & frame["formation_date"].notna()
    if ((frame.loc[labelled_event, "formation_date"] < frame.loc[labelled_event, "start_date"])
            | (frame.loc[labelled_event, "formation_date"] > frame.loc[labelled_event, "end_date"])).any():
        raise ValueError("A candidate formation_date must fall inside its start_date/end_date window.")
    if frame.loc[positive, "formation_date"].isna().any():
        raise ValueError("Present labels need a valid formation_date.")
    if (frame.loc[labelled_event, "price_level"].isna()
            | (frame.loc[labelled_event, "price_level"] <= 0)).any():
        raise ValueError("Manually labelled pattern candidates need a positive numeric price_level.")
    if not frame.loc[labelled_event, "confirmation_status"].isin(("Confirmed", "Unconfirmed")).all():
        raise ValueError("Manually labelled pattern candidates need confirmation_status Confirmed or Unconfirmed.")
    if frame.loc[labelled_event].duplicated(["ticker", "pattern_type", "formation_date"]).any():
        raise ValueError("Duplicate manually labelled candidate for the same ticker, type, and date.")

    # Split windows must be chronological and non-overlapping for each ticker.
    for ticker, ticker_rows in frame.loc[labelled].groupby("ticker"):
        bounds = {}
        for split in SPLITS:
            rows = ticker_rows.loc[ticker_rows["split"] == split]
            if not rows.empty:
                bounds[split] = (rows["start_date"].min(), rows["end_date"].max())
        ordered = [(name, bounds[name]) for name in SPLITS if name in bounds]
        for (prev_name, prev), (next_name, nxt) in zip(ordered, ordered[1:]):
            if prev[1] >= nxt[0]:
                raise ValueError(f"{ticker} {prev_name} and {next_name} windows must be chronological and non-overlapping.")

    # An Absent row with a formation_date records a reviewed false candidate event;
    # without one it records a fully reviewed negative coverage window.
    absent = frame.loc[(frame["validation_label"] == "Absent")
                       & frame["formation_date"].isna()].sort_values("start_date")
    for (ticker, pattern, split), rows in absent.groupby(["ticker", "pattern_type", "split"]):
        last_end = None
        for row in rows.itertuples():
            if last_end is not None and row.start_date <= last_end:
                raise ValueError(f"Overlapping Absent windows for {ticker} {pattern} ({split}).")
            last_end = row.end_date
    return frame.reset_index(drop=True)


def _metric_row(pattern, tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {
        "pattern_type": pattern, "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives": tn, "precision": precision,
        "recall": recall, "f1": f1, "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _candidate_key(ticker, candidate):
    return (ticker, candidate["name"], pd.Timestamp(candidate["formed_date"]).normalize(),
            round(float(candidate["price_level"]), 6))


def evaluate_pattern_annotations(annotations, prices_by_ticker: dict[str, pd.DataFrame],
                                 split="test", date_tolerance_days=7,
                                 detector=detect_chart_patterns) -> dict:
    """Evaluate on explicit labelled coverage only, truncating OHLC at each window end.

    Present rows are manually verified pattern events. An Absent row with a
    formation_date is a reviewed false-candidate event; an Absent row without
    one is a negative coverage window. Uncertain rows are excluded. Predictions
    outside reviewed windows are not scored because their ground truth is unknown.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of: {', '.join(SPLITS)}")
    if not isinstance(date_tolerance_days, int) or date_tolerance_days < 0:
        raise ValueError("date_tolerance_days must be a non-negative integer.")
    frame = validate_pattern_annotations(annotations)
    selected = frame.loc[(frame["split"] == split)
                         & frame["validation_label"].isin(("Present", "Absent"))].copy()
    empty_by_pattern = pd.DataFrame([_metric_row(name, 0, 0, 0, 0) for name in PATTERN_TYPES])
    if selected.empty:
        return {"overall": _metric_row("Overall", 0, 0, 0, 0),
                "by_pattern": empty_by_pattern, "total_labelled_patterns": 0,
                "correctly_detected": 0, "missed_patterns": 0, "false_detections": 0,
                "eligible_detections": pd.DataFrame(), "matches": pd.DataFrame(),
                "excluded_uncertain": int(((frame["split"] == split)
                                           & (frame["validation_label"] == "Uncertain")).sum())}

    price_map = {str(ticker).upper(): prices for ticker, prices in prices_by_ticker.items()}
    missing = sorted(set(selected["ticker"]) - set(price_map))
    if missing:
        raise ValueError(f"Real OHLC data is required for annotated ticker(s): {', '.join(missing)}")

    candidate_map = {}
    coverage = []
    for ann in selected.itertuples(index=False):
        predictions = detector(price_map[ann.ticker], as_of=ann.end_date)
        keys = []
        lo = ann.start_date.normalize()
        hi = ann.end_date.normalize()
        for candidate in predictions:
            if candidate["name"] != ann.pattern_type:
                continue
            formed = pd.Timestamp(candidate["formed_date"]).normalize()
            if lo <= formed <= hi and pd.Timestamp(candidate["date"]) <= ann.end_date:
                key = _candidate_key(ann.ticker, candidate)
                candidate_map.setdefault(key, {"ticker": ann.ticker, **candidate})
                keys.append(key)
        coverage.append((ann, keys))

    positives = selected.loc[selected["validation_label"] == "Present"]
    matched_ids, matched_keys, matches = set(), set(), []
    for ann in positives.itertuples(index=False):
        keys = next(keys for row, keys in coverage if row.annotation_id == ann.annotation_id)
        choices = []
        for key in keys:
            if key in matched_keys:
                continue
            detected_date = pd.Timestamp(candidate_map[key]["formed_date"]).normalize()
            distance = abs((detected_date - ann.formation_date.normalize()).days)
            if distance <= date_tolerance_days:
                choices.append((distance, key))
        if choices:
            distance, key = min(choices, key=lambda item: item[0])
            matched_ids.add(ann.annotation_id)
            matched_keys.add(key)
            matches.append({"annotation_id": ann.annotation_id, "ticker": ann.ticker,
                            "pattern_type": ann.pattern_type, "formation_date": ann.formation_date,
                            "detected_formation_date": candidate_map[key]["formed_date"],
                            "date_difference_days": distance,
                            "detection_date": candidate_map[key]["date"]})

    eligible_keys = {key for _, keys in coverage for key in keys}
    false_keys = eligible_keys - matched_keys
    rows = []
    for pattern in PATTERN_TYPES:
        true_rows = positives.loc[positives["pattern_type"] == pattern]
        tp = int(true_rows["annotation_id"].isin(matched_ids).sum())
        fn = len(true_rows) - tp
        fp = sum(candidate_map[key]["name"] == pattern for key in false_keys)
        tn = sum(row.pattern_type == pattern and row.validation_label == "Absent"
                 and pd.isna(row.formation_date) and not keys
                 for row, keys in coverage)
        rows.append(_metric_row(pattern, tp, int(fp), fn, int(tn)))
    totals = {key: sum(row[key] for row in rows)
              for key in ("true_positives", "false_positives", "false_negatives", "true_negatives")}
    overall = _metric_row("Overall", totals["true_positives"], totals["false_positives"],
                          totals["false_negatives"], totals["true_negatives"])
    candidate_rows = []
    for key in sorted(eligible_keys, key=lambda value: (value[0], value[1], value[2])):
        candidate = candidate_map[key]
        candidate_rows.append({
            "ticker": candidate["ticker"], "pattern_type": candidate["name"],
            "start_date": candidate.get("start_date"), "formation_date": candidate["formed_date"],
            "end_date": candidate.get("end_date"), "detection_date": candidate["date"],
            "price_level": candidate["price_level"], "confirmation_status": candidate["status"],
            "evaluation": "TP" if key in matched_keys else "FP",
            "validation": candidate["validation"],
        })
    return {
        "overall": overall, "by_pattern": pd.DataFrame(rows),
        "total_labelled_patterns": len(positives), "correctly_detected": totals["true_positives"],
        "missed_patterns": totals["false_negatives"], "false_detections": totals["false_positives"],
        "eligible_detections": pd.DataFrame(candidate_rows), "matches": pd.DataFrame(matches),
        "excluded_uncertain": int(((frame["split"] == split)
                                   & (frame["validation_label"] == "Uncertain")).sum()),
        "evaluated_negative_windows": int((selected["validation_label"] == "Absent").sum()),
        "split": split, "date_tolerance_days": date_tolerance_days,
    }
