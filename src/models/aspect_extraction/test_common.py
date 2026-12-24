import unittest

from .common import (
    extraction_metrics, match_annotation, maximum_bipartite_matches,
    normalize_with_map, pipeline_metrics,
)
from .train import merge_predictions


class MatchingTests(unittest.TestCase):
    def test_repeated_literal_is_not_arbitrarily_resolved(self):
        result = match_annotation("길이가 길고 길이가 아쉬워요", "길이가")
        self.assertEqual(result["status"], "multiple")
        self.assertIsNone(result["start"])
        self.assertEqual(len(result["candidates"]), 2)

    def test_whitespace_normalization_roundtrip_to_raw_coordinates(self):
        text = "착용감이  \n  정말 좋아요"
        result = match_annotation(text, "착용감이 정말 좋아요")
        self.assertEqual(result["status"], "normalized_unique")
        self.assertEqual(text[result["start"]:result["end"]], result["evidence"])
        normalized, _ = normalize_with_map(result["evidence"])
        self.assertEqual(normalized, "착용감이 정말 좋아요")


class MetricTests(unittest.TestCase):
    def test_empty_predictions_are_all_false_negatives(self):
        gold = {"1": [{"aspect": "길이", "start": 0, "end": 2, "sentiment": "negative"}]}
        measured = extraction_metrics(gold, {"1": []})
        self.assertEqual(measured["exact_micro"]["fn"], 1)
        self.assertEqual(measured["exact_micro"]["tp"], 0)

    def test_one_prediction_cannot_match_two_relaxed_gold_spans(self):
        gold = [
            {"aspect": "길이", "start": 0, "end": 4},
            {"aspect": "길이", "start": 2, "end": 6},
        ]
        predicted = [{"aspect": "길이", "start": 1, "end": 5}]
        matched = maximum_bipartite_matches(gold, predicted, lambda g, p: g["aspect"] == p["aspect"] and max(0, min(g["end"], p["end"]) - max(g["start"], p["start"])) >= 2)
        self.assertEqual(matched, 1)

    def test_overlapping_and_repeated_aspect_spans_are_preserved(self):
        gold = {"1": [
            {"aspect": "핏", "start": 0, "end": 4, "sentiment": "positive"},
            {"aspect": "핏", "start": 2, "end": 6, "sentiment": "negative"},
        ]}
        pred = {"1": [
            {"aspect": "핏", "start": 0, "end": 4},
            {"aspect": "핏", "start": 2, "end": 6},
        ]}
        self.assertEqual(extraction_metrics(gold, pred)["exact_micro"]["tp"], 2)

    def test_window_duplicate_merge_keeps_only_identical_tuple(self):
        rows = [
            {"review_id": "1", "aspect": "핏", "evidence": "좋아요", "start": 0, "end": 3, "score": 0.6},
            {"review_id": "1", "aspect": "핏", "evidence": "좋아요", "start": 0, "end": 3, "score": 0.8},
            {"review_id": "1", "aspect": "핏", "evidence": "아요", "start": 1, "end": 3, "score": 0.7},
        ]
        merged = merge_predictions(rows)["1"]
        self.assertEqual(len(merged), 2)
        self.assertEqual(max(item["score"] for item in merged if item["start"] == 0), 0.8)

    def test_pipeline_counts_extraction_fp_and_fn(self):
        gold = {"1": [{"aspect": "길이", "start": 0, "end": 2, "sentiment": "negative"}]}
        pred = {"1": [{"aspect": "핏", "start": 3, "end": 5, "sentiment": "positive"}]}
        measured = pipeline_metrics(gold, pred)["exact_micro"]
        self.assertEqual((measured["tp"], measured["fp"], measured["fn"]), (0, 1, 1))


if __name__ == "__main__":
    unittest.main()
