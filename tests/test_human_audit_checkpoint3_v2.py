from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from src.llm_insight.human_audit_v2 import (
    ASPECTS,
    CHECKLIST_FIELDS,
    NORMALIZED_FIELDS,
    SCHEMA_VERSION,
    TRUTH_FIELDS,
    active_truth,
    create_workbook,
    evaluate_source,
    freeze_truth,
    generate_stage2,
    normalize_truth,
    read_csv,
    read_workbook,
    recalculate,
    validate_checklist,
    validate_normalized_sentiments,
    verify_stage_hashes,
    write_csv,
)


def truth_row(
    aspect: str = "색상",
    present: str = "yes",
    sentiments: tuple[str, ...] = ("positive",),
    row_type: str = "candidate",
    audit_id: str | None = None,
) -> dict:
    review_id = "00123"
    row = {
        "schema_version": SCHEMA_VERSION,
        "audit_id": audit_id if audit_id is not None else f"{row_type}:{review_id}:{aspect}",
        "row_type": row_type,
        "review_id": review_id,
        "original_text": "가상 원문",
        "aspect": aspect,
        "candidate_quotes": "[]",
        "actual_present": present,
        "sentiment_positive": "yes" if "positive" in sentiments else "",
        "sentiment_neutral": "yes" if "neutral" in sentiments else "",
        "sentiment_negative": "yes" if "negative" in sentiments else "",
        "sentiment_uncertain": "yes" if "uncertain" in sentiments else "",
        "note": "",
        "added_by_human": "yes" if row_type == "additional" else "no",
    }
    return row


def normalized(aspect: str, present: str, sentiments: list[str], added: str = "no") -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "audit_id": f"x:{aspect}",
        "review_id": "r1",
        "aspect": aspect,
        "actual_present": present,
        "actual_sentiments": json.dumps(sentiments),
        "note": "",
        "added_by_human": added,
    }


class HumanAuditV2Tests(unittest.TestCase):
    def test_multiple_sentiments_partial_prediction_is_tp_and_fn(self):
        rows = [normalized("색상", "yes", ["positive", "negative"])]
        result = evaluate_source(rows, {("r1", "색상", "positive")})
        self.assertEqual(result["aspect_sentiment_micro"]["tp"], 1)
        self.assertEqual(result["aspect_sentiment_micro"]["fn"], 1)
        self.assertEqual(result["aspect_sentiment_micro"]["fp"], 0)

    def test_yes_columns_convert_to_internal_sentiment_array(self):
        converted = normalize_truth(
            [truth_row("색상", "yes", ("positive", "negative"))],
            require_complete=True,
        )
        self.assertEqual(
            json.loads(converted[0]["actual_sentiments"]),
            ["positive", "negative"],
        )

    def test_human_no_with_prediction_is_presence_and_sentiment_fp(self):
        rows = [normalized("색상", "no", [])]
        result = evaluate_source(rows, {("r1", "색상", "positive")})
        self.assertEqual(result["aspect_presence_micro"]["fp"], 1)
        self.assertEqual(result["aspect_sentiment_micro"]["fp"], 1)

    def test_aspect_uncertain_excludes_source_for_all_sources(self):
        rows = [normalized("색상", "uncertain", [])]
        first = evaluate_source(rows, {("r1", "색상", "positive")})
        second = evaluate_source(rows, {("r1", "색상", "negative")})
        self.assertEqual(first["coverage"]["presence_excluded_uncertain_count"], 1)
        self.assertEqual(second["coverage"]["presence_excluded_uncertain_count"], 1)
        self.assertEqual(first["aspect_presence_micro"]["tp"], 0)
        self.assertEqual(second["aspect_sentiment_micro"]["fp"], 0)

    def test_sentiment_uncertain_keeps_presence_only(self):
        rows = [normalized("색상", "yes", ["uncertain"])]
        result = evaluate_source(rows, {("r1", "색상", "positive")})
        self.assertEqual(result["aspect_presence_micro"]["tp"], 1)
        self.assertEqual(result["coverage"]["sentiment_excluded_review_aspect_count"], 1)
        self.assertEqual(result["aspect_sentiment_micro"]["tp"], 0)

    def test_human_added_yes_is_recall_denominator(self):
        rows = [normalized("냄새", "yes", ["negative"], "yes")]
        result = evaluate_source(rows, set())
        self.assertEqual(result["aspect_presence_micro"]["fn"], 1)
        self.assertEqual(result["aspect_sentiment_micro"]["fn"], 1)

    def test_unused_additional_and_blank_note_are_allowed(self):
        row = truth_row("", "", (), "additional", "additional:00123:01")
        self.assertEqual(normalize_truth([row], require_complete=True), [])
        row = truth_row("색상")
        row["note"] = ""
        self.assertEqual(len(normalize_truth([row], require_complete=True)), 1)

    def test_incomplete_candidate_and_invalid_combinations_are_blocked(self):
        incomplete = truth_row("색상", "", ())
        with self.assertRaises(ValueError):
            normalize_truth([incomplete], require_complete=True)
        empty_sentiment = truth_row("색상", "yes", ())
        with self.assertRaises(ValueError):
            normalize_truth([empty_sentiment], require_complete=True)
        combined = truth_row("색상", "yes", ("uncertain", "positive"))
        with self.assertRaises(ValueError):
            normalize_truth([combined], require_complete=True)

    def test_invalid_aspect_duplicate_and_invalid_yes_value_are_blocked(self):
        invalid = truth_row("없는속성")
        with self.assertRaises(ValueError):
            normalize_truth([invalid], require_complete=True)
        row = truth_row()
        with self.assertRaises(ValueError):
            normalize_truth([row, dict(row)], require_complete=True)
        row = truth_row()
        row["sentiment_positive"] = "Y"
        with self.assertRaises(ValueError):
            normalize_truth([row], require_complete=True)

    def test_internal_sentiment_duplicates_and_invalid_values_are_blocked(self):
        row = normalized("색상", "yes", ["positive", "positive"])
        with self.assertRaises(ValueError):
            validate_normalized_sentiments(row)
        row["actual_sentiments"] = json.dumps(["other"])
        with self.assertRaises(ValueError):
            validate_normalized_sentiments(row)

    def test_review_checked_must_be_complete(self):
        row = {
            "schema_version": SCHEMA_VERSION, "review_id": "00123",
            "review_checked": "", "legacy_material_seen": "", "note": "",
        }
        with self.assertRaises(ValueError):
            validate_checklist([row], {"00123"}, complete=True)

    def test_rules_and_truth_guards_block_later_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)
            with self.assertRaises(RuntimeError):
                freeze_truth(private, private / "missing.json", confirmed=True)
            with self.assertRaises(RuntimeError):
                active_truth(private)
            with self.assertRaises(RuntimeError):
                generate_stage2(private)
            with self.assertRaises(RuntimeError):
                recalculate(private, private / "preferences.csv", private / "claims.csv")

    def test_hash_mismatch_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            truth = root / "normalized_truth.csv"
            checklist = root / "normalized_checklist.csv"
            source = root / "source.csv"
            truth.write_text("a", encoding="utf-8")
            checklist.write_text("b", encoding="utf-8")
            source.write_text("c", encoding="utf-8")
            manifest = {
                "normalized_truth_sha256": "wrong",
                "normalized_checklist_sha256": "wrong",
                "source_files": {"source.csv": "wrong"},
            }
            with self.assertRaises(RuntimeError):
                verify_stage_hashes(manifest, root)

    def test_csv_bom_korean_and_string_review_id_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "truth.csv"
            row = truth_row()
            write_csv(path, [row], TRUTH_FIELDS)
            self.assertEqual(path.read_bytes()[:3], b"\xef\xbb\xbf")
            loaded = read_csv(path)[0]
            self.assertEqual(loaded["review_id"], "00123")
            self.assertEqual(loaded["original_text"], "가상 원문")

    def test_xlsx_roundtrip_and_no_hidden_source_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.xlsx"
            truth = [truth_row()]
            checklist = [{
                "schema_version": SCHEMA_VERSION, "review_id": "00123",
                "original_text": "가상 원문", "aspects_to_check": json.dumps(ASPECTS, ensure_ascii=False),
                "review_checked": "", "legacy_material_seen": "", "note": "",
            }]
            create_workbook(path, truth, checklist, "가상 안내")
            truth_loaded, checklist_loaded = read_workbook(path)
            self.assertEqual(truth_loaded[0]["audit_id"], truth[0]["audit_id"])
            self.assertEqual(truth_loaded[0]["review_id"], "00123")
            self.assertEqual(checklist_loaded[0]["review_id"], "00123")
            workbook = load_workbook(path)
            self.assertTrue(all(sheet.sheet_state == "visible" for sheet in workbook.worksheets))
            forbidden = {"gold_present", "gold_sentiment", "model", "validation_status"}
            for sheet in workbook.worksheets:
                values = {str(cell.value) for row in sheet.iter_rows() for cell in row if cell.value is not None}
                self.assertFalse(forbidden & values)

    def test_gold_uses_same_scoring_logic(self):
        rows = [normalized("품질", "yes", ["negative"])]
        gold = evaluate_source(rows, {("r1", "품질", "negative")})
        model = evaluate_source(rows, {("r1", "품질", "negative")})
        self.assertEqual(gold, model)


if __name__ == "__main__":
    unittest.main()
