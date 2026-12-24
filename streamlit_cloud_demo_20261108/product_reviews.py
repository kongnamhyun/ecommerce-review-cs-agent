"""Display previously generated, public-only product aggregates."""
from html import escape
import json
from pathlib import Path
import re

SENTIMENTS = {"positive": "긍정", "neutral": "중립", "negative": "부정"}
SECTIONS = {"liked": "이런 점을 좋게 평가했어요", "before_buying": "이 점은 참고해 주세요"}
KEYS = {"schema_version", "product_id", "display_name", "review_count", "summary_status",
        "human_reviewed", "summary", "overall_counts", "aspects"}
PUBLIC_TEXT = re.compile(r"[<>\r\n]|https?://|www\.|@|\d{7,}|\[비식별|\bAIza[\w-]+", re.I)


def ensure(condition, label):
    if not condition:
        raise ValueError(label)


def safe_text(value, maximum):
    return isinstance(value, str) and 0 < len(value.strip()) <= maximum and not PUBLIC_TEXT.search(value)


def count(value, upper):
    return type(value) is int and 0 <= value <= upper


def validate(report):
    ensure(isinstance(report, dict) and set(report) == KEYS and report["schema_version"] == 1, "invalid report fields")
    ensure(isinstance(report["product_id"], str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", report["product_id"]), "invalid product id")
    ensure(safe_text(report["display_name"], 100) or report["display_name"] == f"무신사 상품 {report['product_id']}", "invalid display name")
    n = report["review_count"]
    ensure(type(n) is int and n >= 0 and type(report["human_reviewed"]) is bool, "invalid report metadata")
    ensure(report["summary_status"] in {"ready", "empty", "failed"}, "invalid summary status")
    overall = report["overall_counts"]
    ensure(isinstance(overall, dict) and set(overall) == set(SENTIMENTS) and
           all(count(v, n) for v in overall.values()) and sum(overall.values()) <= n, "invalid overall counts")
    seen = set()
    ensure(isinstance(report["aspects"], list), "invalid aspect array")
    for row in report["aspects"]:
        ensure(isinstance(row, dict) and set(row) == {"aspect", "mention_count", "counts"}, "invalid aspect fields")
        polarity = row["counts"]
        ensure(safe_text(row["aspect"], 50) and row["aspect"] not in seen and count(row["mention_count"], n), "invalid aspect")
        seen.add(row["aspect"])
        ensure(isinstance(polarity, dict) and set(polarity) == set(SENTIMENTS) and
               all(count(v, row["mention_count"]) for v in polarity.values()) and
               row["mention_count"] <= sum(polarity.values()), "invalid aspect counts")
    summary = report["summary"]
    ensure(isinstance(summary, dict) and set(summary) == set(SECTIONS), "invalid sections")
    phrases = set()
    for section, items in summary.items():
        ensure(isinstance(items, list) and len(items) <= 3, "invalid item count")
        for item in items:
            ensure(isinstance(item, dict) and set(item) == {"points"}, "invalid item fields")
            points = item["points"]
            ensure(isinstance(points, list) and 1 <= len(points) <= 2, "invalid point count")
            for point in points:
                ensure(isinstance(point, dict) and set(point) == {"text", "sentiment", "unique_review_count"}, "invalid point fields")
                ensure(safe_text(point["text"], 150) and point["text"] not in phrases and
                       point["sentiment"] in SENTIMENTS and count(point["unique_review_count"], n)
                       and point["unique_review_count"] > 0, "invalid summary point")
                phrases.add(point["text"])
            primary = {"positive"} if section == "liked" else {"negative", "neutral"}
            ensure(points[0]["sentiment"] in primary, "invalid primary sentiment")
    ensure((report["summary_status"] == "ready") == bool(phrases), "summary status mismatch")
    if report["summary_status"] in {"ready", "empty"}:
        ensure(sum(overall.values()) == n, "analysis incomplete")
    return report


def read_products(folder):
    products = {}
    malformed = False
    for path in sorted(Path(folder).glob("*.json")):
        try:
            value = validate(json.loads(path.read_text(encoding="utf-8")))
            ensure(value["product_id"] not in products, "duplicate product")
            products[value["product_id"]] = value
        except (ValueError, KeyError, OSError, TypeError):
            malformed = True
    return products, malformed


def summary_html(report):
    chunks = [
        '<section aria-label="후기 요약" style="background:#f8f4ff;color:#282333;border:1px solid #ddd0ee;'
        'border-radius:18px;padding:1.35rem 1.55rem;overflow-wrap:anywhere">',
        '<h2 style="margin:0 0 .25rem">후기 요약</h2>',
        f'<p style="color:#634f77;margin:0 0 .8rem">수집한 후기 {report["review_count"]}건 분석 · '
        f'{"사람 검토 완료" if report["human_reviewed"] else "검토 전 초안"}</p>'
    ]
    if report["summary_status"] == "failed":
        chunks.append("<p>요약을 완료하지 못했어요. 저장된 감성·속성 집계를 확인해 주세요.</p>")
    elif report["summary_status"] == "empty":
        chunks.append("<p>표시할 근거가 충분한 요약 항목이 없어요.</p>")
    else:
        for index, (section, title) in enumerate(SECTIONS.items()):
            style = "border-top:1px solid #e2d7ef;margin-top:1rem;padding-top:1rem" if index else ""
            chunks.append(f'<div style="{style}"><h3 style="color:#50366a">{title}</h3>')
            items = report["summary"][section]
            if not items:
                chunks.append("<p>표시할 근거가 충분한 항목이 없어요.</p>")
            for item in items:
                chunks.append('<div style="margin:.8rem 0;line-height:1.7">')
                for point in item["points"]:
                    minority = "소수 의견 · " if point["unique_review_count"] <= 2 else ""
                    chunks.append(f'<div>{escape(point["text"])} '
                                  f'<small style="color:#634f77">({minority}해당 요약에 연결된 후기 수 {point["unique_review_count"]}건)</small></div>')
                chunks.append("</div>")
            chunks.append("</div>")
    chunks.append("</section>")
    return "".join(chunks)


def render(st, report):
    st.title(report["display_name"])
    st.caption(f'분석 후기 {report["review_count"]}건')
    st.markdown(summary_html(report), unsafe_allow_html=True)
    st.subheader("전체 감성 분포")
    total = sum(report["overall_counts"].values())
    for column, (sentiment, label) in zip(st.columns(3), SENTIMENTS.items()):
        n = report["overall_counts"][sentiment]
        column.metric(label, f"{n}건 · {n / total:.1%}" if total else "집계 없음")
    st.caption("비율의 분모는 전체 감성 분류에 성공한 후기 수입니다.")
    st.subheader("속성별 의견 집계")
    st.caption("같은 후기가 여러 속성·감성에 포함될 수 있습니다. 속성 전체 건수와 해당 요약에 연결된 후기 수는 따로 집계합니다.")
    if report["aspects"]:
        st.dataframe([
            {"속성": row["aspect"], "언급 후기": row["mention_count"],
             **{label: row["counts"][key] for key, label in SENTIMENTS.items()}}
            for row in report["aspects"]
        ], hide_index=True, width="stretch")
    else:
        st.info("표시할 속성 집계가 없어요.")
