"""Export a validated public product report tied to the exact source CSV."""

from __future__ import annotations

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys
from types import ModuleType

from product_report_summary import build_model_reactions


ROOT = Path(__file__).resolve().parents[1]
# The archived public view is standard-library only and never runs analysis.
CONTRACT = (
    ROOT / "models/llm_insight_prototype/musinsa_6710476_report_20261118"
    / "automatic_summary_v1_20261118/deploy/product_reviews.py"
)
CONTRACT_SHA256 = "e724847a62d4b98aa4a2ea43f9748594d7977f367dd4c6bf941e9f47a49254fe"
BUYER_REPORT_VERSION = 2
BUYER_REPORT_FIELDS = {"model_reactions", "sample_pages"}
HAR_COVERAGE = "har_coverage"
BINDING_KEYS = {"schema_version", "product_id", "review_count", "csv_sha256", "public_report", "public_report_sha256"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_binding(path: Path) -> dict:
    binding = json.loads(path.read_bytes())
    require(isinstance(binding, dict) and set(binding) == BINDING_KEYS, "지원하지 않는 검증 결과 매니페스트입니다.")
    require(type(binding["schema_version"]) is int and binding["schema_version"] == 1,
            "지원하지 않는 매니페스트 버전입니다.")
    for field in ("csv_sha256", "public_report_sha256"):
        value = binding[field]
        require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
                f"매니페스트의 {field} 값이 올바르지 않습니다.")
    require(isinstance(binding["product_id"], str) and bool(binding["product_id"]),
            "매니페스트에 상품 번호가 필요합니다.")
    require(type(binding["review_count"]) is int and binding["review_count"] > 0,
            "매니페스트의 후기 수가 올바르지 않습니다.")
    require(isinstance(binding["public_report"], str), "공개 결과 경로가 필요합니다.")
    public_path = Path(binding["public_report"])
    require(not public_path.is_absolute() and ".." not in public_path.parts and public_path.name == "public_report.json",
            "공개 결과는 저장소 기준 상대 경로의 public_report.json이어야 합니다.")
    return binding


def load_contract() -> ModuleType:
    # Execute only the known, pinned local renderer. The binding never supplies code.
    code = CONTRACT.read_bytes()
    require(sha256(code).hexdigest() == CONTRACT_SHA256, "기존 공개 리포트 렌더러의 해시가 일치하지 않습니다.")
    module = ModuleType("archived_public_report")
    exec(compile(code, str(CONTRACT), "exec"), module.__dict__)
    return module


def validate_report(report: dict, contract: ModuleType) -> dict:
    if not isinstance(report, dict) or report.get("schema_version") != BUYER_REPORT_VERSION:
        return contract.validate(report)
    require(type(report["schema_version"]) is int and BUYER_REPORT_FIELDS <= report.keys(),
            "구매자 리포트 형식이 올바르지 않습니다.")
    # Preserve the pinned validation for confirmed sentences and existing aggregates.
    core = {key: value for key, value in report.items() if key not in BUYER_REPORT_FIELDS | {HAR_COVERAGE}}
    contract.validate({**core, "schema_version": 1})
    require(report["summary_status"] in {"ready", "empty"}, "분석이 완료된 리포트가 필요합니다.")
    pages = report["sample_pages"]
    require(isinstance(pages, list) and len(pages) <= report["review_count"]
            and all(type(page) is int and page >= 0 for page in pages) and pages == sorted(set(pages)),
            "표본 페이지가 올바르지 않습니다.")
    if HAR_COVERAGE in report:
        validate_har_coverage(report[HAR_COVERAGE], report["review_count"], pages)
    reactions = report["model_reactions"]
    expected = build_model_reactions(report["summary"], report["aspects"])
    require(json.dumps(reactions, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "주요 반응이 속성별 모델 집계와 일치하지 않습니다.")
    return report


def validate_har_coverage(coverage, review_count, pages):
    require(isinstance(coverage, dict) and coverage.keys() == {"total_reviews", "total_pages"}
            and all(type(x) is int for x in coverage.values()), "올바르지 않은 HAR 수집 정보입니다.")
    total, count = coverage["total_reviews"], coverage["total_pages"]
    require(bool(pages) and 0 < count <= total and review_count <= total
            and len(pages) <= count and 0 <= pages[0] <= pages[-1] < count,
            "HAR 수집 건수 또는 페이지가 올바르지 않습니다.")


def read_verified_report(csv_path: Path, binding: dict, contract: ModuleType) -> tuple[dict, bytes]:
    with csv_path.open("rb") as stream:
        csv_hash = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            csv_hash.update(chunk)
    require(csv_hash.hexdigest() == binding["csv_sha256"],
            "CSV가 이 분석 결과의 원본과 일치하지 않습니다. 이 CSV를 분석·검증한 결과를 지정해 주세요.")

    raw = (ROOT / binding["public_report"]).read_bytes()
    require(sha256(raw).hexdigest() == binding["public_report_sha256"],
            "공개 결과의 해시가 다릅니다. 검증된 public_report.json을 확인해 주세요.")
    report = validate_report(json.loads(raw), contract)
    require(report["product_id"] == binding["product_id"] and report["review_count"] == binding["review_count"],
            "공개 결과의 상품 번호 또는 후기 수가 매니페스트와 다릅니다.")
    require(report["summary_status"] in {"ready", "empty"}, "분석이 완료된 공개 결과만 내보낼 수 있습니다.")
    return report, raw


def format_sample_scope(pages: list[int], review_count: int) -> str:
    if not pages:
        return ""
    if len(pages) == 1:
        label = str(pages[0])
    elif pages[-1] - pages[0] + 1 == len(pages):
        label = f"{pages[0]}~{pages[-1]}"
    else:
        return f"비연속 {len(pages)}개 페이지 표본 {review_count}건"
    return f"{label}페이지 표본 {review_count}건"


def buyer_summary_html(report: dict, contract: ModuleType, caption: str) -> str:
    review_status = "사람 검토 완료" if report["human_reviewed"] else "검토 전 초안"
    chunks = [
        '<section aria-label="후기 요약" style="background:#f8f4ff;color:#282333;border:1px solid #ddd0ee;'
        'border-radius:18px;padding:1.35rem 1.55rem;overflow-wrap:anywhere">',
        '<h2 style="margin:0 0 .25rem">후기 요약</h2>',
        f'<p style="color:#634f77;margin:0 0 .8rem">{escape(caption)} · {review_status}</p>',
    ]
    for index, (section, title) in enumerate(contract.SECTIONS.items()):
        style = "border-top:1px solid #e2d7ef;margin-top:1rem;padding-top:1rem" if index else ""
        chunks.append(f'<div style="{style}"><h3 style="color:#50366a">{title}</h3>')
        items = report["summary"][section]
        if items:
            for item in items:
                chunks.append('<div style="margin:.8rem 0;line-height:1.7">')
                for point in item["points"]:
                    count = point["unique_review_count"]
                    minority = "소수 의견 · " if count <= 2 else ""
                    chunks.append(f'<div>{escape(point["text"])} '
                                  f'<small style="color:#634f77">({minority}원문 확인 {count}건)</small></div>')
                chunks.append("</div>")
        else:
            reaction = report["model_reactions"][section]
            if reaction["items"]:
                sentiment = contract.SENTIMENTS[reaction["sentiment"]]
                chunks.append('<p class="note"><strong>주요 반응 · 속성별 모델 집계</strong></p><ul>')
                for row in reaction["items"]:
                    chunks.append(f'<li>{escape(row["aspect"])} {sentiment} {row["model_review_count"]}건</li>')
                chunks.append("</ul>")
            else:
                chunks.append("<p>이 표본에서 모델이 분류한 해당 의견은 없어요</p>")
        chunks.append("</div>")
    chunks.append("</section>")
    return "".join(chunks)


def render_html(report: dict, contract: ModuleType, *, sample_page: int | None = None,
                ai_caption: bool = False, confirmed_opinions: bool = False) -> str:
    display_name = escape(report["display_name"])
    product_id = escape(report["product_id"])
    n = report["review_count"]
    scope = f"분석 후기 <strong>{n}건</strong>"
    is_buyer_report = report["schema_version"] == BUYER_REPORT_VERSION
    if is_buyer_report:
        pages = report["sample_pages"]
        if (har := report.get(HAR_COVERAGE)) is not None:
            total, count = har["total_reviews"], har["total_pages"]
            label = "HAR 기준 전체 수집" if n == total and len(pages) == count else "HAR 부분 수집"
            sample = f"{label} · 후기 {n:,}/{total:,}건 · 페이지 {len(pages):,}/{count:,}개"
        else:
            sample = format_sample_scope(pages, n)
        scope = f"<strong>{sample}</strong>" if sample else ""
        caption = sample or f"후기 {n}건"
        card_scope = f"{caption} · AI 분석"
        summary = buyer_summary_html(report, contract, card_scope)
    else:
        summary = contract.summary_html(report)
        if sample_page is not None:
            sample = f"{sample_page}페이지 표본 {n}건"
            scope = f"<strong>{sample}</strong>"
            card_scope = f"{sample} · AI 분석" if ai_caption else f"{sample} 분석"
        else:
            card_scope = f"후기 {n}건 · AI 분석"
            if ai_caption:
                scope = ""
        if sample_page is not None or ai_caption:
            caption = f"수집한 후기 {n}건 분석 · "
            require(summary.count(caption) == 1, "요약 카드에 분석 범위를 표시할 수 없습니다.")
            summary = summary.replace(caption, f"{card_scope} · ", 1)
    scope = f" · {scope}" if scope else ""
    aspect_heading = "속성별 의견 집계"
    aspect_note = "같은 후기가 여러 속성이나 감성에 포함될 수 있습니다. 요약의 연결 근거는 해당 요약에 연결된 고유 후기 수입니다."
    if confirmed_opinions and not is_buyer_report:
        summary = summary.replace("연결 근거 ", "원문 확인 ")
    if is_buyer_report or confirmed_opinions:
        aspect_heading = "속성별 모델 집계"
        aspect_note = "카드 건수는 세부 문장을 뒷받침하는 고유 후기 수입니다. 표는 모델 분류 집계이며 같은 후기가 여러 속성이나 감성에 포함될 수 있습니다."
    overall_note = ""
    if is_buyer_report:
        overall_note = '\n  <p class="note">전체 감성은 후기 한 건씩 분류합니다. 속성별 모델 집계는 후기에 언급된 속성마다 따로 셉니다.</p>'
    metrics = []
    for key, label in contract.SENTIMENTS.items():
        count = report["overall_counts"][key]
        metrics.append(f'<div class="metric"><dt>{label}</dt><dd>{count}건 <small>{count / n:.1%}</small></dd></div>')
    rows = []
    for aspect in report["aspects"]:
        numbers = [aspect["mention_count"], *(aspect["counts"][key] for key in contract.SENTIMENTS)]
        cells = "".join(f"<td>{number}</td>" for number in numbers)
        rows.append(f'<tr><th scope="row">{escape(aspect["aspect"])}</th>{cells}</tr>')
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>{display_name} 후기 리포트</title>
<style>
  :root {{ color-scheme: light; font-family: system-ui, "Malgun Gothic", sans-serif; color: #282333; }}
  body {{ margin: 0; background: #f8f7fa; line-height: 1.65; }}
  main {{ max-width: 920px; margin: auto; padding: 32px 20px 56px; }}
  h1 {{ margin: 0; font-size: clamp(1.4rem, 4vw, 1.9rem); }}
  h2 {{ margin: 0 0 .5rem; font-size: 1.2rem; }}
  header {{ margin-bottom: 1.25rem; }}
  header p, .note {{ color: #625b6a; margin: .35rem 0; }}
  .block {{ margin-top: 1.25rem; padding: 1.2rem; border: 1px solid #e1dbe8; border-radius: 14px; background: white; }}
  .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: .65rem; margin: 0; }}
  .metric {{ padding: .65rem .85rem; background: #f7f4fb; border-radius: 8px; }}
  dd {{ margin: 0; font-size: 1.25rem; font-weight: 700; }}
  dd small {{ display: block; font-size: .8rem; font-weight: 400; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: .5rem; border-bottom: 1px solid #ebe5ef; white-space: nowrap; text-align: right; }}
  th:first-child {{ text-align: left; }}
  thead {{ background: #f6f2fa; }}
</style>
</head>
<body>
<main>
<header>
  <h1>{display_name} 후기 리포트</h1>
  <p>상품 번호 <strong>{product_id}</strong>{scope}</p>
</header>
{summary}
<section class="block" aria-labelledby="sentiment">
  <h2 id="sentiment">전체 감성 분포</h2>
  <dl class="metrics">{"".join(metrics)}</dl>{overall_note}
</section>
<section class="block" aria-labelledby="aspects">
  <h2 id="aspects">{aspect_heading}</h2>
  <p class="note">{aspect_note}</p>
  <div class="table-wrap">
    <table>
      <thead><tr><th scope="col">속성</th><th scope="col">언급 후기</th><th scope="col">긍정</th><th scope="col">중립</th><th scope="col">부정</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
</section>
</main>
</body>
</html>
"""


def export(csv_path: Path, manifest: Path, output_dir: Path) -> None:
    binding = load_binding(manifest)
    contract = load_contract()
    report, report_bytes = read_verified_report(csv_path, binding, contract)
    html_bytes = render_html(report, contract).encode("utf-8")
    output_dir.mkdir(parents=True, exist_ok=False)
    created = []
    try:
        for name, content in (("report.html", html_bytes), ("report.json", report_bytes)):
            path = output_dir / name
            with path.open("xb") as stream:
                created.append(path)
                stream.write(content)
    except OSError:
        for path in created:
            path.unlink()
        output_dir.rmdir()
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="분석에 사용한 원본 CSV")
    parser.add_argument("--manifest", type=Path, required=True, help="원본 CSV와 검증된 공개 결과의 연결 매니페스트")
    parser.add_argument("--output-dir", type=Path, required=True, help="아직 존재하지 않는 출력 폴더")
    args = parser.parse_args()
    try:
        export(args.csv, args.manifest, args.output_dir)
    except FileExistsError:
        print(f"출력 폴더가 이미 있습니다. 새 경로를 지정해 주세요. {args.output_dir}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"리포트 생성 실패. {error}", file=sys.stderr)
        return 1
    print(args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
