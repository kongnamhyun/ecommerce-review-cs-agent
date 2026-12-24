"""Offline regression tests for evidence-based product cards."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import product_report_summary as summary
import export_delivery_report as delivery


def fixture(reviews, evidence):
    rows = [{"review_id": rid, "model_text": text} for rid, text in reviews.items()]
    findings = [{"finding_id": f"F{i}", "review_id": rid, "aspect": aspect,
                 "sentiment": sentiment, "quote": quote}
                for i, (rid, aspect, sentiment, quote) in enumerate(evidence)]
    counts = []
    for aspect in dict.fromkeys(f["aspect"] for f in findings):
        groups = {s: sorted({f["review_id"] for f in findings if f["aspect"] == aspect and f["sentiment"] == s})
                  for s in summary.LABELS}
        counts.append({"aspect": aspect, "sentiment_review_ids": groups,
                       "mentioned_reviews": len({rid for ids in groups.values() for rid in ids}),
                       **{s: len(ids) for s, ids in groups.items()}})
    return rows, {"aspect_counts": counts, "verified_findings": findings}


class OfflineProductSummaryTests(unittest.TestCase):
    def test_unrecognized_details_keep_model_counts_only(self):
        args = fixture({"1": "금방 보풀이 생기고 거칠어요.", "2": "표면이 까끌거려요."}, [
            ("1", "소재", "negative", "금방 보풀이 생기고"),
            ("1", "소재", "negative", "거칠어요"),
            ("2", "소재", "negative", "표면이 까끌거려요"),
        ])
        self.assertEqual(summary.build_summary(*args), {"before_buying": [], "liked": []})
        self.assertEqual(args[1]["aspect_counts"][0]["negative"], 2)

    def test_separate_belt_opinions_and_warmth_deduplicate_each_claim(self):
        args = fixture({"1": "일체형 벨트가 불편해요.", "2": "벨트가 분리형 버클이었으면 좋겠어요.",
                        "3": "따뜻하네요."}, [
            ("1", "기능", "negative", "일체형 벨트가 불편해요."),
            ("1", "기능", "negative", "일체형 벨트가 불편해요."),
            ("2", "기능", "negative", "벨트가 분리형 버클이었으면 좋겠어요."),
            ("3", "기능", "positive", "따뜻하네요."),
        ])
        cards = summary.build_summary(*args)
        belt = cards["before_buying"][0]["points"]
        warmth = cards["liked"][0]["points"][0]
        self.assertEqual([point["unique_review_count"] for point in belt], [1, 1])
        self.assertEqual(belt[0]["review_ids"], ["1"])
        self.assertEqual(belt[0]["finding_ids"], ["F0", "F1"])
        self.assertEqual(warmth["text"], "따뜻하다고 평가한 후기가 있었어요.")
        self.assertEqual(warmth["unique_review_count"], 1)

    def test_negation_and_reported_quote_do_not_enter_card(self):
        args = fixture({"1": "따뜻하고 편하다는 말을 들었지만 저는 그렇지 않아요.",
                        "2": "전혀 안 따뜻해요.", "3": "따뜻해요. 라는 후기를 봤어요."}, [
            ("1", "기능", "positive", "따뜻하고"), ("2", "기능", "positive", "따뜻해요."),
            ("3", "기능", "positive", "따뜻해요."),
        ])
        self.assertEqual(summary.build_summary(*args)["liked"], [])
        self.assertEqual(args[1]["aspect_counts"][0]["positive"], 3)

    def test_external_product_scope_does_not_leak_into_current_opinion(self):
        args = fixture({"1": "전에 입던 옷은 총장이 짧아요. 이 옷은 총장이 딱 맞아요.",
                        "2": "총장이 짧아요. 재질은 좋아요.",
                        "3": "다른 제품을 써봤어요. 총장이 짧네요."}, [
            ("1", "길이", "negative", "총장이 짧아요."),
            ("1", "길이", "positive", "총장이 딱 맞아요."),
            ("2", "길이", "negative", "총장이 짧아요."),
            ("3", "길이", "negative", "총장이 짧네요."),
        ])
        bad, good = summary.build_summary(*args)["before_buying"][0]["points"]
        self.assertEqual(bad["review_ids"], ["2"])
        self.assertEqual(good["review_ids"], ["1"])
        self.assertEqual(args[1]["aspect_counts"][0]["negative"], 3)

    def test_separate_positive_and_negative_statements_from_one_review(self):
        args = fixture({"1": "따뜻해요. 일체형 벨트가 불편해요."}, [
            ("1", "기능", "positive", "따뜻해요."), ("1", "기능", "negative", "일체형 벨트가 불편해요."),
        ])
        cards = summary.build_summary(*args)
        self.assertEqual(cards["liked"][0]["topic"], "보온")
        self.assertEqual(cards["before_buying"][0]["topic"], "벨트 사용")
        for section in cards.values():
            self.assertEqual(section[0]["points"][0]["review_ids"], ["1"])

    def test_verified_findings_must_match_body_and_aggregate(self):
        args = fixture({"1": "코가 찡해요."}, [("1", "냄새", "negative", "흔적 없는 인용")])
        with self.assertRaisesRegex(ValueError, "입력 본문"):
            summary.build_summary(*args)
        args[1]["verified_findings"][0]["quote"] = "코가 찡해요."
        args[1]["aspect_counts"][0]["negative"] = 0
        with self.assertRaisesRegex(ValueError, "고유 후기 집계"):
            summary.build_summary(*args)

    def test_no_findings_leaves_both_sections_empty(self):
        self.assertEqual(summary.build_summary(*fixture({"1": "샀어요."}, [])),
                         {"before_buying": [], "liked": []})


class ModelReactionsTests(unittest.TestCase):
    def test_top_three_use_unique_model_counts_and_fixed_aspect_tie_order(self):
        aspects = [{"aspect": name, "counts": {"positive": count, "negative": 0}}
                   for name, count in [("크기", 2), ("감촉", 2), ("기능", 4), ("디자인", 0), ("색상", 2)]]
        fallback = summary.build_model_reactions({"liked": [], "before_buying": []}, aspects)
        self.assertEqual(fallback["liked"], {"sentiment": "positive", "items": [
            {"aspect": "기능", "model_review_count": 4}, {"aspect": "감촉", "model_review_count": 2},
            {"aspect": "색상", "model_review_count": 2},
        ]})
        self.assertEqual(fallback["before_buying"], {"sentiment": "negative", "items": []})

    def test_sections_use_confirmed_opinions_or_model_counts_independently(self):
        contract = delivery.load_contract()
        point = {"text": "따뜻하다고 평가한 후기가 있었어요.", "sentiment": "positive", "unique_review_count": 1}
        report = {
            "schema_version": delivery.BUYER_REPORT_VERSION, "product_id": "1", "display_name": "상품 1",
            "review_count": 3, "sample_pages": [0, 1, 2], "human_reviewed": False, "summary_status": "ready",
            "summary": {"liked": [{"points": [point]}], "before_buying": []},
            "overall_counts": {"positive": 3, "neutral": 0, "negative": 0},
            "aspects": [{"aspect": "색상", "mention_count": 3,
                         "counts": {"positive": 2, "neutral": 0, "negative": 1}}],
        }
        report["model_reactions"] = summary.build_model_reactions(report["summary"], report["aspects"])
        self.assertNotIn("liked", report["model_reactions"])
        html = delivery.render_html(delivery.validate_report(report, contract), contract)
        self.assertIn("0~2페이지 표본 3건", html)
        self.assertIn("원문 확인 1건", html)
        self.assertIn("주요 반응 · 속성별 모델 집계", html)
        self.assertIn("색상 부정 1건", html)
        report["model_reactions"]["before_buying"]["items"][0]["model_review_count"] = 2
        with self.assertRaisesRegex(ValueError, "모델 집계와 일치"):
            delivery.validate_report(report, contract)

    def test_no_classified_opinions_gets_empty_state_without_zero_rows(self):
        contract = delivery.load_contract()
        report = {"summary": {"liked": [], "before_buying": []}, "human_reviewed": False}
        report["model_reactions"] = summary.build_model_reactions(report["summary"], [])
        html = delivery.buyer_summary_html(report, contract, "표본")
        self.assertEqual(html.count("이 표본에서 모델이 분류한 해당 의견은 없어요"), 2)
        self.assertNotIn("주요 반응 · 속성별 모델 집계", html)


if __name__ == "__main__":
    unittest.main()
