"""Checkpoint-2 safety and deterministic processing tests (no LLM calls)."""
from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from src.llm_insight.aggregation import aggregate
from src.llm_insight.batching import make_batches, recovery_batch
from src.llm_insight.data_adapter import ROOT, proxy_id
from src.llm_insight.extraction import unique_known
from src.llm_insight.guards import assert_allowed_input, assert_disjoint, assert_split
from src.llm_insight.report_generation import NUMBER, seller_input
from src.llm_insight.runner import context, fewshot_examples
from src.llm_insight.schemas import validate_extraction
from src.llm_insight.validation import coverage, validate_findings


def review(review_id: str, text: str = "사이즈가 작아요") -> dict:
    return {"review_id": review_id, "product_id": "p", "product_name": "상품", "text": text}


def output(review_id: str, findings: list[dict]) -> dict:
    return {"review_id": review_id, "findings": findings}


def finding(aspect="사이즈", sentiment="negative", quote="사이즈가 작아요", detail="작게 나옴") -> dict:
    return {"aspect": aspect, "sentiment": sentiment, "quote": quote, "detail": detail}


class Checkpoint2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.dataset, cls.selected = context()

    def test_01_test_path_is_blocked(self):
        with self.assertRaises(ValueError):
            assert_allowed_input(ROOT, ROOT / "data/model/aspect_sentiment_test.csv")

    def test_02_validation_path_is_blocked(self):
        with self.assertRaises(ValueError):
            assert_allowed_input(ROOT, ROOT / "Women's clothing data/Validation/labels.zip")

    def test_03_unapproved_split_is_blocked(self):
        with self.assertRaises(ValueError):
            assert_split(pd.DataFrame({"model_split": ["test"]}), "dev")

    def test_04_train_dev_overlap_is_blocked(self):
        with self.assertRaises(ValueError):
            assert_disjoint({"1", "2"}, {"2", "3"})

    def test_05_raw_review_restore_and_product_link(self):
        rows = self.selected["train_smoke"] + self.selected["dev"]
        self.assertEqual(len(rows), 37)
        self.assertTrue(all(row["text"] for row in rows))
        self.assertTrue(all(row["product_name"] == self.config["product"]["canonical_name"] for row in rows))
        self.assertTrue(all(len(self.dataset["records"][row["review_id"]]["RawText"]) > 0 for row in rows))

    def test_06_proxy_is_canonical_name_hash_not_shop_id(self):
        self.assertEqual(proxy_id(self.config["product"]["canonical_name"]), self.config["product"]["proxy_id"])

    def test_07_smoke_selection_is_deterministic_and_disjoint(self):
        ids = [row["review_id"] for row in self.selected["train_smoke"]]
        self.assertEqual(ids, sorted(ids, key=int)[:5])
        self.assertFalse(set(ids) & {row["review_id"] for row in self.selected["dev"]})

    def test_08_missing_review_is_detected(self):
        value = coverage(["1", "2"], [output("1", [])])
        self.assertEqual(value["missing_review_ids"], ["2"])
        self.assertEqual(value["coverage"], 0.5)

    def test_09_recovery_batch_contains_only_missing_reviews(self):
        cfg = {**self.config, "product": {"proxy_id": "p", "canonical_name": "상품"}}
        batches = recovery_batch(["2"], {"1": review("1"), "2": review("2")}, "x", cfg, "prompt")
        self.assertEqual([r["review_id"] for b in batches for r in b["reviews"]], ["2"])

    def test_10_before_after_coverage(self):
        before = coverage(["1", "2"], [output("1", [])])
        after = coverage(["1", "2"], [output("1", []), output("2", [])])
        self.assertEqual((before["coverage"], after["coverage"]), (0.5, 1.0))

    def test_11_unresolved_is_not_filled_with_empty_findings(self):
        combined = unique_known([output("1", [])], {"1", "2"})
        self.assertNotIn("2", combined)

    def test_12_unknown_and_duplicate_review_ids_detected(self):
        value = coverage(["1"], [output("1", []), output("1", []), output("X", [])])
        self.assertEqual(value["unknown_review_ids"], ["X"])
        self.assertEqual(value["duplicate_review_ids"], ["1"])

    def test_13_schema_rejects_unknown_review_shape(self):
        value = {"schema_version": "1.0", "batch_id": "b", "product_id": "p", "reviews": [{"review_id": "1"}]}
        with self.assertRaises(Exception):
            validate_extraction(value, "b", "p")

    def test_14_exact_quote_validation(self):
        rows = validate_findings("p", [review("1")], [output("1", [finding()])], "m", "b")
        self.assertEqual(rows[0]["validation_status"], "exact_match")

    def test_15_normalized_quote_validation(self):
        rows = validate_findings("p", [review("1", "좋아요\n정말 예뻐요")], [output("1", [finding("디자인", "positive", "좋아요 정말 예뻐요", "예쁨")])], "m", "b")
        self.assertEqual(rows[0]["validation_status"], "normalized_match")

    def test_16_nonexistent_quote_is_blocked(self):
        rows = validate_findings("p", [review("1")], [output("1", [finding(quote="없는 문장")])], "m", "b")
        self.assertEqual(rows[0]["validation_status"], "failed")

    def test_17_invalid_aspect_and_sentiment_are_blocked(self):
        values = [finding(aspect="배송"), finding(sentiment="mixed")]
        rows = validate_findings("p", [review("1")], [output("1", values)], "m", "b")
        self.assertEqual([row["validation_status"] for row in rows], ["invalid_aspect", "invalid_sentiment"])

    def test_18_duplicate_finding_is_marked(self):
        item = finding()
        rows = validate_findings("p", [review("1")], [output("1", [item, dict(item)])], "m", "b")
        self.assertEqual([row["validation_status"] for row in rows], ["exact_match", "duplicate"])

    def test_19_aggregation_uses_unique_reviews_and_excludes_failed(self):
        valid = {"review_id": "1", "aspect": "사이즈", "sentiment": "negative", "detail": "작게 나옴", "llm_quote": "작아요", "validation_status": "exact_match"}
        duplicate_review = {**valid, "llm_quote": "너무 작아요"}
        failed = {**valid, "review_id": "2", "validation_status": "failed"}
        value = aggregate([valid, duplicate_review, failed], 2, ["1", "2"])
        self.assertEqual(value["aspects"][0]["mention_count"], 1)
        self.assertEqual(value["valid_finding_count"], 2)

    def test_20_opposite_details_remain_separate(self):
        base = {"aspect": "사이즈", "sentiment": "negative", "llm_quote": "q", "validation_status": "exact_match"}
        rows = [{**base, "review_id": "1", "detail": "작게 나옴"}, {**base, "review_id": "2", "detail": "크게 나옴"}]
        details = aggregate(rows, 2, ["1", "2"])["aspects"][0]["details"]
        self.assertEqual({row["detail"] for row in details}, {"작게 나옴", "크게 나옴"})

    def test_21_code_aggregate_numbers_match_seller_input(self):
        row = {"review_id": "1", "aspect": "사이즈", "sentiment": "negative", "detail": "작게 나옴", "llm_quote": "작아요", "validation_status": "exact_match"}
        agg = aggregate([row], 2, ["1", "2"])
        item = seller_input(agg)[0]
        self.assertEqual(item["mention_count"], 1)
        self.assertEqual(item["ratio"], 0.5)
        self.assertFalse(NUMBER.search("사이즈 안내를 점검해 보세요"))

    def test_22_fewshot_is_train_only_and_has_no_dev_or_test_ids(self):
        examples, used = fewshot_examples(self.config, self.dataset, self.selected)
        self.assertTrue(set(used) <= {row["review_id"] for row in self.selected["train_smoke"]})
        self.assertFalse(set(used) & {row["review_id"] for row in self.selected["dev"]})
        self.assertTrue(all("test" not in row["input"]["review_id"].lower() for row in examples))

    def test_23_batch_assigns_every_review_exactly_once(self):
        rows = [review(str(i), "좋아요 " * 50) for i in range(6)]
        cfg = {
            **self.config,
            "product": {"proxy_id": "p", "canonical_name": "상품"},
            "token_budget": {**self.config["token_budget"], "max_estimated_prompt_tokens": 10000},
        }
        batches = make_batches(rows, "unit", cfg, "prompt")
        ids = [row["review_id"] for batch in batches for row in batch["reviews"]]
        self.assertEqual(ids, [str(i) for i in range(6)])


if __name__ == "__main__":
    unittest.main()
