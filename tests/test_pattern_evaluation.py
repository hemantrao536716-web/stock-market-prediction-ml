"""Manual pattern annotation and evaluation tests."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.pattern_evaluation import (
    ANNOTATION_COLUMNS,
    annotation_evaluation_readiness,
    create_annotation_template,
    evaluate_pattern_annotations,
    export_annotations_csv,
    load_annotation_store,
    load_test_annotation_prices,
    save_annotation,
    update_annotation_store,
    validate_pattern_annotations,
)


def annotation(annotation_id, start, formation, end, label, split="test",
               pattern="Double Top", status="Confirmed", level=100):
    return {
        "annotation_id": annotation_id, "ticker": "AAPL", "pattern_type": pattern,
        "start_date": start, "formation_date": formation, "end_date": end,
        "price_level": level if label == "Present" else "",
        "neckline": "", "confirmation_status": status if label == "Present" else "",
        "validation_label": label, "split": split, "notes": "manually reviewed",
    }


class PatternEvaluationTests(unittest.TestCase):
    def test_saved_annotation_creation_preserves_template_and_requires_human_review(self):
        with tempfile.TemporaryDirectory() as folder:
            template = create_annotation_template(Path(folder) / "template.csv")
            store = Path(folder) / "saved.csv"
            row = annotation("manual-1", "2024-01-01", "2024-01-05", "2024-01-20", "Present")
            with self.assertRaisesRegex(ValueError, "human review confirmation"):
                save_annotation(store, row)
            saved = save_annotation(store, row, human_confirmed=True, template_path=template)
            self.assertEqual(len(saved), 1)
            self.assertEqual(len(pd.read_csv(template)), 0)
            self.assertEqual(len(load_annotation_store(store, template)), 1)

    def test_duplicate_id_and_candidate_are_rejected_when_saving(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "saved.csv"
            first = annotation("same-id", "2024-01-01", "2024-01-05", "2024-01-20", "Present")
            save_annotation(store, first, human_confirmed=True)
            with self.assertRaisesRegex(ValueError, "Duplicate annotation_id"):
                save_annotation(store, first, human_confirmed=True)
            duplicate_candidate = annotation("new-id", "2024-01-01", "2024-01-05", "2024-01-20", "Present")
            with self.assertRaisesRegex(ValueError, "Duplicate manually labelled candidate"):
                save_annotation(store, duplicate_candidate, human_confirmed=True)

    def test_edit_save_preserves_ids_and_updates_values(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "saved.csv"
            row = annotation("manual-1", "2024-01-01", "2024-01-05", "2024-01-20", "Present")
            saved = save_annotation(store, row, human_confirmed=True)
            saved.loc[0, "notes"] = "reviewed again"
            with self.assertRaisesRegex(ValueError, "human review confirmation"):
                update_annotation_store(store, saved)
            updated = update_annotation_store(store, saved, human_confirmed=True)
            self.assertEqual(updated.loc[0, "notes"], "reviewed again")
            with self.assertRaisesRegex(ValueError, "preserve every existing annotation_id"):
                update_annotation_store(store, saved.iloc[0:0], human_confirmed=True)

    def test_csv_export_contains_schema_and_manual_row(self):
        frame = pd.DataFrame([annotation("export-me", "2024-01-01", "2024-01-05", "2024-01-20", "Present")])
        exported = export_annotations_csv(frame)
        self.assertEqual(exported.splitlines()[0].split(","), list(ANNOTATION_COLUMNS))
        self.assertIn("export-me", exported)
        self.assertIn("Present", exported)

    def test_evaluation_readiness_ignores_uncertain_labels(self):
        rows = [
            annotation("present", "2024-01-01", "2024-01-05", "2024-01-20", "Present"),
            annotation("negative", "2024-02-01", "", "2024-02-20", "Absent"),
            annotation("uncertain", "2024-03-01", "", "2024-03-20", "Uncertain"),
        ]
        status = annotation_evaluation_readiness(pd.DataFrame(rows), minimum_per_class=1)
        self.assertEqual((status["positive_count"], status["negative_count"], status["uncertain_count"]), (1, 1, 1))
        self.assertTrue(status["ready"])
        self.assertFalse(annotation_evaluation_readiness(pd.DataFrame(rows), minimum_per_class=2)["ready"])

    def test_template_is_headers_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = create_annotation_template(Path(folder) / "annotations.csv")
            loaded = pd.read_csv(path)
        self.assertEqual(list(loaded.columns), list(ANNOTATION_COLUMNS))
        self.assertEqual(len(loaded), 0)

    def test_template_creation_never_overwrites_existing_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "annotations.csv"
            path.write_text("reviewed labels", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                create_annotation_template(path)
            self.assertEqual(path.read_text(encoding="utf-8"), "reviewed labels")

    def test_evaluation_counts_tp_fp_fn_and_explicit_negative_tn(self):
        rows = [
            annotation("event-1", "2024-01-01", "2024-01-05", "2024-01-20", "Present"),
            annotation("negative-1", "2024-02-01", "", "2024-02-28", "Absent"),
            annotation("negative-2", "2024-03-01", "", "2024-03-31", "Absent"),
            annotation("uncertain-1", "2024-04-01", "", "2024-04-30", "Uncertain"),
        ]

        def detector(_prices, as_of=None, **kwargs):
            cutoff = pd.Timestamp(as_of)
            if cutoff <= pd.Timestamp("2024-01-20"):
                return [{"name": "Double Top", "formed_date": pd.Timestamp("2024-01-05"),
                         "date": pd.Timestamp("2024-01-10"), "price_level": 100.0,
                         "status": "Confirmed", "validation": "neckline break",
                         "start_date": pd.Timestamp("2024-01-03"),
                         "end_date": pd.Timestamp("2024-01-05")}]
            if cutoff <= pd.Timestamp("2024-02-28"):
                return [{"name": "Double Top", "formed_date": pd.Timestamp("2024-02-10"),
                         "date": pd.Timestamp("2024-02-20"), "price_level": 105.0,
                         "status": "Confirmed", "validation": "neckline break",
                         "start_date": pd.Timestamp("2024-02-04"),
                         "end_date": pd.Timestamp("2024-02-10")}]
            # No candidate after the test cutoff: this negative window is a TN.
            return []

        real_ohlc = pd.DataFrame(
            {"High": [102.0] * 100, "Low": [98.0] * 100, "Close": [100.0] * 100},
            index=pd.date_range("2024-01-01", periods=100),
        )
        result = evaluate_pattern_annotations(pd.DataFrame(rows), {"AAPL": real_ohlc},
                                              detector=detector)
        overall = result["overall"]
        self.assertEqual((overall["true_positives"], overall["false_positives"],
                          overall["false_negatives"], overall["true_negatives"]), (1, 1, 0, 1))
        self.assertEqual(overall["precision"], 0.5)
        self.assertEqual(overall["recall"], 1.0)
        self.assertAlmostEqual(overall["f1"], 2 / 3)
        self.assertEqual(overall["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertEqual(result["excluded_uncertain"], 1)
        self.assertEqual(result["eligible_detections"]["evaluation"].tolist(), ["TP", "FP"])

    def test_unmatched_positive_is_false_negative(self):
        rows = [annotation("event", "2024-01-01", "2024-01-05", "2024-01-20", "Present")]
        prices = pd.DataFrame({"High": [10.0], "Low": [9.0], "Close": [9.5]},
                              index=pd.to_datetime(["2024-01-01"]))
        result = evaluate_pattern_annotations(pd.DataFrame(rows), {"AAPL": prices},
                                              detector=lambda *_args, **_kwargs: [])
        self.assertEqual(result["missed_patterns"], 1)
        self.assertEqual(result["overall"]["false_negatives"], 1)
        self.assertIsNone(result["overall"]["precision"])
        self.assertEqual(result["overall"]["recall"], 0.0)

    def test_rejected_candidate_is_false_positive_not_negative_window(self):
        rejected = annotation("rejected", "2024-01-01", "2024-01-05", "2024-01-20", "Absent")
        rejected["price_level"] = 100
        rejected["confirmation_status"] = "Unconfirmed"
        prices = pd.DataFrame({"High": [101.0], "Low": [99.0], "Close": [100.0]},
                              index=pd.to_datetime(["2024-01-01"]))
        candidate = {"name": "Double Top", "formed_date": pd.Timestamp("2024-01-05"),
                     "date": pd.Timestamp("2024-01-10"), "price_level": 100.0,
                     "status": "Unconfirmed", "validation": "waiting"}
        result = evaluate_pattern_annotations(pd.DataFrame([rejected]), {"AAPL": prices},
                                              detector=lambda *_args, **_kwargs: [candidate])
        self.assertEqual(result["overall"]["false_positives"], 1)
        self.assertEqual(result["overall"]["true_negatives"], 0)

    def test_missing_columns_and_invalid_label_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            validate_pattern_annotations(pd.DataFrame({"ticker": ["AAPL"]}))
        rows = [annotation("bad", "2024-01-01", "2024-01-05", "2024-01-20", "Maybe")]
        with self.assertRaisesRegex(ValueError, "Invalid validation_label"):
            validate_pattern_annotations(pd.DataFrame(rows))

    def test_duplicate_ids_and_duplicate_formation_are_rejected(self):
        row = annotation("same", "2024-01-01", "2024-01-05", "2024-01-20", "Present")
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_pattern_annotations(pd.DataFrame([row, row]))
        duplicate = annotation("different-id", "2024-01-01", "2024-01-05", "2024-01-20", "Present")
        with self.assertRaisesRegex(ValueError, "Duplicate manually labelled"):
            validate_pattern_annotations(pd.DataFrame([row, duplicate]))

    def test_overlapping_negative_coverage_windows_are_rejected(self):
        rows = [
            annotation("negative-1", "2024-01-01", "", "2024-01-20", "Absent"),
            annotation("negative-2", "2024-01-15", "", "2024-02-01", "Absent"),
        ]
        with self.assertRaisesRegex(ValueError, "Overlapping Absent"):
            validate_pattern_annotations(pd.DataFrame(rows))

    def test_chronological_splits_are_enforced(self):
        rows = [
            annotation("train", "2024-02-01", "2024-02-05", "2024-02-10", "Present", "train"),
            annotation("validation", "2024-01-01", "2024-01-05", "2024-01-10", "Present", "validation"),
        ]
        with self.assertRaisesRegex(ValueError, "chronological"):
            validate_pattern_annotations(pd.DataFrame(rows))

    def test_evaluation_requires_real_prices_for_each_ticker(self):
        rows = [annotation("event", "2024-01-01", "2024-01-05", "2024-01-20", "Present")]
        with self.assertRaisesRegex(ValueError, "Real OHLC data is required"):
            evaluate_pattern_annotations(pd.DataFrame(rows), {})

    def test_detector_is_cut_off_at_annotation_end(self):
        rows = [annotation("event", "2024-01-01", "2024-01-05", "2024-01-20", "Present")]
        prices = pd.DataFrame({"High": [10.0], "Low": [9.0], "Close": [9.5]},
                              index=pd.to_datetime(["2024-01-01"]))
        cutoffs = []
        def detector(_prices, as_of=None, **kwargs):
            cutoffs.append(pd.Timestamp(as_of))
            return []
        evaluate_pattern_annotations(pd.DataFrame(rows), {"AAPL": prices}, detector=detector)
        self.assertEqual(cutoffs, [pd.Timestamp("2024-01-20")])

    def test_real_price_loader_retries_once_and_never_generates_demo_data(self):
        rows = [annotation("event", "2024-01-01", "2024-01-05", "2024-01-20", "Present")]
        calls = []
        real_history = pd.DataFrame({"Close": [10.0]}, index=pd.to_datetime(["2023-01-01"]))

        def downloader(ticker, start=None, end=None):
            calls.append((ticker, start, end))
            if len(calls) == 1:
                raise ConnectionError("temporary network failure")
            return real_history

        data, errors = load_test_annotation_prices(
            pd.DataFrame(rows), retries=1, pause_seconds=0, downloader=downloader
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "AAPL")
        self.assertEqual(calls[0][1], pd.Timestamp("2023-01-01").date())
        self.assertEqual(calls[0][2], pd.Timestamp("2024-01-20").date())
        self.assertIs(data["AAPL"], real_history)
        self.assertEqual(errors, {})

    def test_empty_test_split_returns_no_claimed_metrics(self):
        rows = [annotation("train-only", "2024-01-01", "2024-01-05", "2024-01-20",
                           "Present", split="train")]
        prices = pd.DataFrame({"High": [10.0], "Low": [9.0], "Close": [9.5]},
                              index=pd.to_datetime(["2024-01-01"]))
        result = evaluate_pattern_annotations(pd.DataFrame(rows), {"AAPL": prices})
        self.assertEqual(result["total_labelled_patterns"], 0)
        self.assertIsNone(result["overall"]["precision"])
        self.assertEqual(len(result["by_pattern"]), 6)


if __name__ == "__main__":
    unittest.main()
