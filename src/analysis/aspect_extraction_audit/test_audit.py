import unittest

from .audit import boundary_reason, independent_match, window_candidate
from .evaluate import maximum


class AuditUnitTests(unittest.TestCase):
    def test_unicode_end_exclusive_exact_match(self):
        text = "디자인 좋아요"
        found = independent_match(text, "좋아요")
        self.assertEqual((found["start"], found["end"]), (4, 7))
        self.assertEqual(text[found["start"]:found["end"]], "좋아요")

    def test_normalized_match_retains_raw_span(self):
        found = independent_match("사이즈가  좋아요", "사이즈가 좋아요")
        self.assertEqual(found["match"], "normalized_unique")
        self.assertEqual((found["start"], found["end"]), (0, 9))

    def test_whitespace_end_is_not_token_boundary(self):
        cause, detail = boundary_reason([(0, 0), (0, 3), (4, 7), (8, 9), (0, 0)], 0, 8)
        self.assertEqual(cause, "whitespace_or_uncovered_boundary")
        self.assertEqual(detail, ["boundary", "uncovered_character"])

    def test_token_internal_boundary(self):
        cause, detail = boundary_reason([(0, 0), (0, 4), (4, 6), (0, 0)], 1, 6)
        self.assertEqual(cause, "start_inside_token")
        self.assertEqual(detail, ["inside_token", "boundary"])

    def test_window_span_limit_is_distinct(self):
        windows = [[(0, 0), (0, 2), (2, 4), (4, 6), (0, 0)]]
        self.assertEqual(window_candidate(windows, 0, 6, 2), (True, False, 3))

    def test_maximum_matching_is_one_to_one(self):
        gold = [{"x": 0}, {"x": 1}]
        predicted = [{"x": 0}, {"x": 0}]
        self.assertEqual(maximum(gold, predicted, lambda g, p: g["x"] == p["x"]), 1)


if __name__ == "__main__":
    unittest.main()
