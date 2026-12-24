"""Build buyer cards from explicit, product-attributed review evidence."""

from collections import defaultdict
from dataclasses import dataclass
import re


POLICY_VERSION = "direct-opinion-evidence-v2"
METHOD = "원문에서 확인 가능한 세부 의견만 담은 오프라인 요약"
LABELS = {"negative": "부정", "neutral": "중립", "positive": "긍정"}
SECTIONS = {"before_buying": "negative", "liked": "positive"}


@dataclass(frozen=True)
class DetailRule:
    topic: str
    label: str
    pattern: re.Pattern


# A rule associates a reusable clothing expression with a narrow paraphrase.
# Product and topic selection are driven by supported opinions in the input.
DETAIL_RULES = {
    ("길이", "negative"): (
        DetailRule("기장", "기장이 길어 조절이나 수선을 고려한 후기", re.compile(
            r"(?:총장|기장|길이)(?:이|가|도)? 길어서 (?:스트링으로 )?"
            r"(?:조절(?:이 필요해요|해야 해요|하거나 수선해야\s*할\s*거\s*같[아에]요)|수선(?:이 필요해요|해야 해요))"
        )),
        DetailRule("기장", "총장이 짧다는 후기", re.compile(
            r"(?:총\s*기장|총장)(?:이|은|는|도|가)?\s*"
            r"(?:(?:[2-9]?XL|[SML]|\d{2,3})(?:로|을)?\s*(?:골랐|입었|샀|인|인데|이었|였)?(?:는데)?도\s*)?"
            r"(?:제\s*기준\s*)?(?:좀\s*|조금\s*|너무\s*)?짧(?:네요|아요|습니다|았어요)(?:[ㅠㅜ]{1,4})?"
        )),
        DetailRule("밑단 폭", "밑단이 더 넓었으면 한다는 후기", re.compile(
            r"(?:아쉬운 점은 )?밑단(?: 부분)?(?:이|은)? (?:조금 )?더 (?:펑퍼짐\s*했으면|넓었으면)"
            r"(?: (?:좋겠어요|해요)|, (?:스트링|끈)(?:도|이) 있(?:으니|어서))?"
        )),
    ),
    ("길이", "positive"): (
        DetailRule("기장", "기장이 적당하다고 평가한 후기", re.compile(
            r"(?:(?:이|이번)\s*(?:옷|상품|제품)(?:은|는)\s*)?(?:활동\s*하기에\s*)?"
            r"(?:총\s*기장|총장|기장)(?:이|가|은|는)?\s*(?:딱\s*)?(?:좋(?:아요|네요|고|습니다)|맞(?:아요|네요)|적당(?:해요|합니다))"
            r"|딱\s*맞는\s*기장(?:에|이에요)?"
        )),
        DetailRule("기장", "짧은 기장을 좋게 본 후기", re.compile(
            r"(?:그럼에도\s*)?(?:총\s*기장|총장|기장)(?:이|가|은|는)?\s*짧아서\s*좋(?:아요|네요|습니다|은\s*것\s*같아요)"
        )),
    ),
    ("기능", "negative"): (
        DetailRule("벨트 사용", "일체형 벨트가 불편했다는 후기", re.compile(
            r"(?:벨트가 일체형(?:으로 되어)?(?:이라서|이라|있어서)|일체형 벨트가) 불편(?:해요|했어요|합니다|하다|하네요|했네요)"
        )),
        DetailRule("벨트 사용", "분리형 버클을 선호한 후기", re.compile(
            r"벨트(?:가|는) (?:(?:분리|탈착)형 버클(?:이었으면|로 분리되면)"
            r"|버클식으로 (?:붙었다 떨어졌|탈착됐|분리됐)으면) "
            r"(?:좋겠어요|좋았겠지만 끈을 [^.!?]{1,24}(?:방식|구조)(?:입니다|예요))"
        )),
    ),
    ("기능", "positive"): (
        DetailRule("보온", "따뜻하다고 평가한 후기", re.compile(
            r"따(?:뜻|숩)(?:하고|해서|해요|합니다|하네요|했어요|고|네요)"
        )),
    ),
    ("품질", "negative"): (
        DetailRule("건조기 사용", "건조기 사용 시 목 부분에 주름이 생긴다는 후기", re.compile(
            r"건조기(?:에|로)?\s*(?:돌리면|돌리고\s*나니|사용\s*후)\s*"
            r"목\s*(?:부분에?\s*)?(?:주름이?\s*(?:바로\s*)?(?:쭈글\s*거림|생겼어요|생겨요|잡혔어요)|구겨졌어요)"
        )),
    ),
    ("마감", "negative"): (
        DetailRule("수령 상태", "받았을 때 목 부분이 늘어나 있었다는 후기", re.compile(
            r"(?:옷\s*)?목(?:\s*부분)?(?:이|은)?\s*(?:조금\s*|많이\s*)?늘어난\s*(?:제품|상품|옷)(?:을|를)[.\s]*"
            r"받았(?:어요|네요|습니다)"
        )),
    ),
}
SENTENCE_BREAK = re.compile(r"[.!?。\n]")
UNCERTAIN_CONTEXT = re.compile(
    r"않|아니|못|\b안\s|전혀|싶었|기대했|줄\s*알|다는\s*(?:말|후기)|가정|가령|만약|예를\s*들어|으면\s*(?:좋|했)"
)
POST_QUOTE_QUALIFIER = re.compile(r"^[\s'\"”’()]*[이가]?(?:라고|라는|라던|다던|다길래|그렇지\s*않)")
FOREIGN_PRODUCT = re.compile(
    r"(?:다른|이전(?:의)?|예전(?:의)?|기존(?:의)?|전에\s*입던|지난번에\s*산)\s*"
    r"(?:옷|상품|제품|모델|브랜드|팬츠|바지|셔츠|상의|하의)"
    r"|\b(?:매번|예전에|이전에|지난번에|전에\s*산|원래\s*입던)\b"
)
CURRENT_PRODUCT = re.compile(r"(?:이|이번)\s*(?:옷|상품|제품|팬츠|바지|셔츠)(?:은|는|이|가|의|도|을|를|\s|$)")


def supported_context(body, quote):
    """Abstain when the quoted claim has ambiguous scope or an unsupported referent."""
    if body.count(quote) != 1 or FOREIGN_PRODUCT.search(quote):
        return False
    start = body.index(quote)
    prefix, suffix = body[:start], body[start + len(quote):]
    left = SENTENCE_BREAK.split(prefix)[-1]
    right = "" if SENTENCE_BREAK.fullmatch(quote[-1]) else SENTENCE_BREAK.split(suffix, maxsplit=1)[0]
    if (UNCERTAIN_CONTEXT.search(left) or UNCERTAIN_CONTEXT.search(right)
            or FOREIGN_PRODUCT.search(right) or POST_QUOTE_QUALIFIER.match(suffix)):
        return False
    last_foreign = max((m.end() for m in FOREIGN_PRODUCT.finditer(prefix)), default=0)
    return last_foreign == 0 or CURRENT_PRODUCT.search(prefix[last_foreign:] + quote) is not None


def confirmed_points(aspect, sentiment, findings, bodies):
    for rule in DETAIL_RULES.get((aspect, sentiment), ()):
        sources = [f for f in findings
                   if rule.pattern.fullmatch(f["quote"].strip().rstrip(".!?。"))
                   and supported_context(bodies[f["review_id"]], f["quote"])]
        if sources:
            review_ids = sorted({f["review_id"] for f in sources})
            yield rule.topic, {"text": f"{rule.label}가 있었어요.", "sentiment": sentiment,
                               "unique_review_count": len(review_ids), "review_ids": review_ids,
                               "finding_ids": [f["finding_id"] for f in sources]}


def build_summary(rows, aggregate):
    bodies = {row["review_id"]: row["model_text"] for row in rows}
    stats = {row["aspect"]: row for row in aggregate["aspect_counts"]}
    buckets = defaultdict(list)
    seen = set()
    for finding in aggregate["verified_findings"]:
        rid, quote = finding["review_id"], finding["quote"]
        aspect, sentiment, fid = finding["aspect"], finding["sentiment"], finding["finding_id"]
        if (aspect not in stats or sentiment not in LABELS or fid in seen or rid not in bodies
                or not quote.strip() or quote not in bodies[rid]):
            raise ValueError("검증된 요약 근거가 저장된 속성·감성 또는 입력 본문과 일치하지 않습니다.")
        seen.add(fid)
        buckets[aspect, sentiment].append(finding)

    for aspect, row in stats.items():
        by_sentiment = {sentiment: {f["review_id"] for f in buckets.get((aspect, sentiment), [])}
                        for sentiment in LABELS}
        if (any(sorted(ids) != row["sentiment_review_ids"][sentiment] or len(ids) != row[sentiment]
                for sentiment, ids in by_sentiment.items())
                or len(set().union(*by_sentiment.values())) != row["mentioned_reviews"]):
            raise ValueError("속성별 고유 후기 집계가 저장된 근거와 일치하지 않습니다.")

    topics = defaultdict(lambda: defaultdict(list))
    for (aspect, sentiment), findings in buckets.items():
        for topic, point in confirmed_points(aspect, sentiment, findings, bodies):
            topics[aspect, topic][sentiment].append(point)

    selected = set()
    cards = {}
    for section, primary in SECTIONS.items():
        opposite = "negative" if primary == "positive" else "positive"
        candidates = [(key, len({rid for point in sentiments[primary] for rid in point["review_ids"]}))
                      for key, sentiments in topics.items() if key not in selected and primary in sentiments]
        chosen = sorted(candidates, key=lambda item: (-item[1], item[0]))[:3]
        cards[section] = []
        for (aspect, topic), _ in chosen:
            by_sentiment = topics[aspect, topic]
            primary_points = sorted(by_sentiment[primary], key=lambda p: -p["unique_review_count"])
            opposite_points = sorted(by_sentiment.get(opposite, []), key=lambda p: -p["unique_review_count"])
            points = primary_points[:1] + (opposite_points[:1] or primary_points[1:2])
            cards[section].append({"aspect": aspect, "topic": topic, "points": points})
            selected.add((aspect, topic))
    return cards


def build_model_reactions(summary, aspects):
    """Select model counts only for sections without confirmed opinion sentences."""
    reactions = {}
    for section, sentiment in SECTIONS.items():
        if summary[section]:
            continue
        ranked = sorted((row for row in aspects if row["counts"][sentiment] > 0),
                        key=lambda row: (-row["counts"][sentiment], row["aspect"]))
        reactions[section] = {
            "sentiment": sentiment,
            "items": [{"aspect": row["aspect"], "model_review_count": row["counts"][sentiment]}
                      for row in ranked[:3]],
        }
    return reactions
