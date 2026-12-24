"""Staged source-blind human audit workflow for checkpoint 3.5 v2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .data_adapter import ROOT, canonical_name, load_config, load_dataset, load_gold_frame, select_reviews
from .extraction import atomic_json
from .schemas import ASPECTS
from .validation import VALID_STATUSES

SCHEMA_VERSION = "checkpoint3_5_human_audit_v2"
DRAFT_VERSION = "checkpoint3_5_v2_rules_draft_1"
PRIVATE_BASE = ROOT / "models/llm_insight_prototype/human_audit_checkpoint3_v2"
PUBLIC_BASE = ROOT / "reports/llm_insight_prototype/checkpoint_3_5_v2"
LEGACY = ROOT / "models/llm_insight_prototype/human_audit_checkpoint3"
VAL7 = ROOT / "models/llm_insight_prototype/validation_results/dev_validation.csv"
VAL14 = ROOT / "models/llm_insight_prototype/qwen25_14b_frozen_v2/validation_results/dev_validation.csv"
SELLER = ROOT / "models/llm_insight_prototype/qwen25_14b_frozen_v2/comparisons/seller_claim_comparison.csv"
BLIND = LEGACY / "blind_mapping.json"
CLAIM_BLIND = LEGACY / "claim_blind_mapping.json"
METRICS7 = ROOT / "reports/llm_insight_prototype/dev_metrics.json"
METRICS14 = ROOT / "reports/llm_insight_prototype/qwen25_14b_frozen_v2/dev_metrics.json"
CONFIG = ROOT / "configs/llm_insight_prototype.yaml"
POLARITIES = {"positive", "neutral", "negative"}
SENTIMENT_COLUMNS = {
    "sentiment_positive": "positive", "sentiment_neutral": "neutral",
    "sentiment_negative": "negative", "sentiment_uncertain": "uncertain",
}
TRUTH_FIELDS = [
    "schema_version", "audit_id", "row_type", "review_id", "original_text",
    "aspect", "candidate_quotes", "actual_present", *SENTIMENT_COLUMNS,
    "note", "added_by_human",
]
CHECKLIST_FIELDS = [
    "schema_version", "review_id", "original_text", "aspects_to_check",
    "review_checked", "legacy_material_seen", "note",
]
NORMALIZED_FIELDS = [
    "schema_version", "audit_id", "review_id", "aspect", "actual_present",
    "actual_sentiments", "note", "added_by_human",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bundle_hash(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        data, label = path.read_bytes(), path.name.encode()
        digest.update(len(label).to_bytes(8, "big") + label)
        digest.update(len(data).to_bytes(8, "big") + data)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{k: (v or "") for k, v in row.items()} for row in csv.DictReader(stream)]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def write_new(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def table(fields: list[str], rows: list[dict]) -> str:
    clean = lambda value: str(value).replace("|", "\\|").replace("\n", "<br>")
    output = ["| " + " | ".join(fields) + " |", "|" + "|".join("---" for _ in fields) + "|"]
    output += ["| " + " | ".join(clean(row.get(field, "")) for field in fields) + " |" for row in rows]
    return "\n".join(output)


def fresh_roots() -> tuple[Path, Path]:
    if not PRIVATE_BASE.exists() and not PUBLIC_BASE.exists():
        return PRIVATE_BASE, PUBLIC_BASE
    index = 2
    while True:
        private, public = Path(str(PRIVATE_BASE) + f"_r{index}"), Path(str(PUBLIC_BASE) + f"_r{index}")
        if not private.exists() and not public.exists():
            return private, public
        index += 1


def check_schema(row: dict) -> None:
    if row.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"schema mismatch: expected {SCHEMA_VERSION}, got {row.get('schema_version')}; "
            "legacy v1 inputs are rejected"
        )


def grouped(rows: list[dict]) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        result[str(row["review_id"])].append(row)
    return result


def build_templates(config: dict, selected: dict) -> tuple[list[dict], list[dict], dict]:
    review_ids = [row["review_id"] for row in selected["dev"]]
    if len(review_ids) != 32 or len(set(review_ids)) != 32:
        raise ValueError("expected frozen 32-review Dev product")
    reviews = {row["review_id"]: row for row in selected["dev"]}
    gold = load_gold_frame(config, "dev")
    gold = gold[gold["review_id"].isin(review_ids)]
    gold_by, by7, by14 = grouped(gold.to_dict("records")), grouped(read_csv(VAL7)), grouped(read_csv(VAL14))
    output, stats = [], Counter()
    for review_id in review_ids:
        text = reviews[review_id]["text"]
        aspects = sorted({
            row["aspect"] for row in gold_by[review_id] + by7[review_id] + by14[review_id]
            if row.get("aspect")
        })
        for aspect in aspects:
            quotes = {
                row["aspect_text"] for row in gold_by[review_id]
                if row["aspect"] == aspect and row.get("aspect_text")
            } | {
                row["llm_quote"] for row in by7[review_id] + by14[review_id]
                if row.get("aspect") == aspect and row.get("llm_quote")
            }
            ordered = sorted(quotes, key=lambda q: (0, text.find(q), q) if text.find(q) >= 0 else (1, 0, q))
            stats["exact_position"] += sum(text.find(q) >= 0 for q in ordered)
            stats["unresolved_position"] += sum(text.find(q) < 0 for q in ordered)
            output.append({
                "schema_version": SCHEMA_VERSION, "audit_id": f"candidate:{review_id}:{aspect}",
                "row_type": "candidate", "review_id": review_id, "original_text": text,
                "aspect": aspect, "candidate_quotes": json.dumps(ordered, ensure_ascii=False),
                "actual_present": "", "sentiment_positive": "", "sentiment_neutral": "",
                "sentiment_negative": "", "sentiment_uncertain": "", "note": "",
                "added_by_human": "no",
            })
        for index in range(1, 3):
            output.append({
                "schema_version": SCHEMA_VERSION, "audit_id": f"additional:{review_id}:{index:02d}",
                "row_type": "additional", "review_id": review_id, "original_text": text,
                "aspect": "", "candidate_quotes": "[]", "actual_present": "",
                "sentiment_positive": "", "sentiment_neutral": "", "sentiment_negative": "",
                "sentiment_uncertain": "", "note": "", "added_by_human": "yes",
            })
    checklist = [{
        "schema_version": SCHEMA_VERSION, "review_id": rid,
        "original_text": reviews[rid]["text"], "aspects_to_check": json.dumps(ASPECTS, ensure_ascii=False),
        "review_checked": "", "legacy_material_seen": "", "note": "",
    } for rid in review_ids]
    candidates = sum(row["row_type"] == "candidate" for row in output)
    extras = sum(row["row_type"] == "additional" for row in output)
    if (candidates, extras) != (103, 64):
        raise ValueError(f"unexpected row counts: {candidates}, {extras}")
    return output, checklist, dict(stats)


DEFINITIONS = {
    "가격": "가격 수준, 할인, 가성비 등 지불 비용 평가",
    "기능": "보온, 방풍, 수납 등 의류의 구체적 기능 평가",
    "길이": "총장, 소매 등 길이 평가", "냄새": "제품 냄새 평가",
    "두께": "얇음과 두꺼움 평가", "디자인": "모양, 스타일, 외관 평가",
    "마감": "봉제, 박음질, 지퍼, 이음새 등 제작 마감 평가",
    "무게": "가벼움과 무거움 평가", "사이즈": "표기 치수나 크고 작음 평가",
    "색상": "색과 색감 평가", "소재": "원단, 재질, 혼용 소재 평가",
    "신축성": "늘어남과 탄성 평가", "제품구성": "세트 수량과 구성품 평가",
    "착용감": "입었을 때 편안함과 불편함 평가", "촉감": "부드러움과 까슬함 등 표면 감각 평가",
    "품질": "내구성, 불량, 완성도 등 전반적 품질 평가",
    "핏": "착용 실루엣과 몸에 맞는 모양 평가", "활용성": "코디, 상황, 계절상 활용 평가",
}


def codebook() -> str:
    lines = [
        "# 속성 판정 codebook — draft", "", f"- 규칙 버전: {DRAFT_VERSION}",
        "- 상태: draft, 사람 확인 전", "", "## 공식 확인 범위", "",
        "제공된 AI Hub 라벨 JSON과 로컬 구조 감사에서 18개 속성명, Aspect, SentimentText, SentimentPolarity 필드와 원 감성값 1/0/-1을 확인했다. AI Hub 공식 데이터 설명 페이지는 속성·감성 태깅 과제를 설명하지만 현재 확인 자료에는 아래 18개 개별 속성의 서술 정의가 없다. 따라서 의미 설명은 프로젝트 운영 규칙 초안이며 공식 정의가 아니다.",
        "", "- 공식 데이터 설명: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71603",
        "- 로컬 근거: reports/absa_method_review/label_structure_audit.md",
        "- 개별 속성 공식 정의: 공식 정의 미확인", "",
        "| 속성 | 프로젝트 운영 정의 초안 | 공식 개별 정의 |", "|---|---|---|",
    ]
    lines += [f"| {aspect} | {DEFINITIONS[aspect]} | 공식 정의 미확인 |" for aspect in ASPECTS]
    lines += [
        "", "## 공통 판정 원칙", "",
        "- 원문에 직접 언급되거나 한 가지 의미로 분명히 귀결되는 암시가 있을 때만 속성 yes로 판정한다.",
        "- 흔한 속성이라는 이유로 추측하지 않으며 판단이 갈리면 uncertain을 사용한다.",
        "- 감성은 해당 속성에 대한 평가만 기록하고 리뷰 전체 분위기를 옮기지 않는다.",
        "- 같은 속성의 긍정과 부정은 둘 다 선택하며 neutral로 합치지 않는다.",
        "- 속성은 분명하지만 감성을 확정하기 어렵다면 속성 yes, 감성 uncertain을 사용한다.",
        "- 후보에 없는 속성도 원문에 있으면 추가 행에서 18개 속성 중 하나를 선택한다.", "",
        "## 경계 규칙", "",
        "- 마감은 봉제, 박음질, 이음새, 지퍼 부착 등 국소 제작 공정을 우선한다.",
        "- 품질은 내구성, 전반적 불량과 완성도처럼 특정 제작 요소로 한정하기 어려울 때 우선한다.",
        "- 한 표현이 두 속성을 각각 분명히 평가하면 복수 속성을 허용하되 막연한 연상으로 중복하지 않는다.",
        "- 사이즈는 치수와 크고 작음, 핏은 착용 실루엣을 중심으로 구분한다.",
        "- 착용감은 입었을 때 편안함, 촉감은 피부나 손에 닿는 표면 감각을 중심으로 구분한다.", "",
        "이 초안은 기존 Dev 오류에 맞춰 특정 모델에 유리하게 조정하지 않았다.",
    ]
    return "\n".join(lines) + "\n"


def scoring_rules() -> str:
    return f"""# 사람 정답 채점 규칙 — draft

- 버전: {DRAFT_VERSION}
- 상태: draft
- 평가명: 후보 합집합 + 사람 추가 항목 기준 보정 평가

속성 존재는 사람 yes와 출처 있음 TP, 사람 yes와 출처 없음 FN, 사람 no와 출처 있음 FP로 계산한다. uncertain 키는 원본 라벨과 두 모델 모두 동일하게 제외한다. 사람이 추가한 yes도 Recall 분모에 포함한다. 전체 음성 공간을 만들지 않으므로 Accuracy와 전체 TN은 보고하지 않는다.

속성×감성은 고유한 review_id, aspect, sentiment 조합별 TP/FP/FN으로 계산한다. 복수 감성은 각각 별도 정답이다. 속성 yes와 감성 uncertain은 속성 평가에는 포함하지만 감성 평가에서 세 출처 모두 제외한다. 사람 no인데 출처 감성이 있으면 FP다.

원본 AI Hub 라벨은 중복 제거 후 사용하고 quote 검증을 새로 적용하지 않는다. 두 모델은 기존 quote 검증 상태가 exact_match 또는 normalized_match인 저장 예측만 쓴다. 결과는 사람 판정 대비 gold 불일치로 표현하며 gold 오류율로 단정하지 않는다.

보조 지표는 사람 yes, 감성 확정, 출처 속성 매칭 키에서 출처의 고유 감성 조합 중 사람 감성 목록에 포함된 비율이다. 분모와 조합 단위를 밝히며 누락 감성을 충분히 반영하지 못하므로 주 지표로 사용하지 않는다.

Precision, Recall, F1 분모가 0이면 JSON null과 표 N/A를 사용한다. 단일 검토자 한계를 기록한다. 기존 gold 기준 7B/14B 표와 사람 정답 기준 gold/7B/14B 표를 분리하고 기존 dev_metrics.json은 수정하지 않는다.
"""


def instructions(private: Path) -> str:
    incoming = private / "incoming"
    return f"""# 체크포인트 3.5 v2 사람 검토 안내

1단계 자료는 실제 모델명, A/B, 기존 라벨 판정, 예측 감성, quote 검증 상태를 표시하지 않는다. 다만 후보 구성과 인용문의 유무·개수 자체가 출처 단서가 될 수 있어 완전한 블라인드는 아니다. 후보 인용문의 유무나 개수로 출처를 추측하지 말고 원문만으로 판정하세요. 인용문이 비어 있다고 특정 출처 전용 후보로 단정하지 않는다.

구버전 자료를 보았는지는 review_checklist의 legacy_material_seen에 사람이 직접 yes/no/uncertain으로 기록한다. 빈칸을 보지 않음으로 자동 해석하지 않는다.

## 내려받기와 작성

- 권장 XLSX: {private / 'truth_audit_workbook.xlsx'}
- CSV 대안: {private / 'candidate_truth_sheet.csv'} 와 {private / 'review_checklist.csv'}
- 안내: {private / 'codebook.md'}, {private / 'scoring_rules.md'}, 이 파일

VS Code Remote Explorer에서 우클릭 후 Download를 사용할 수 있다. XLSX 하나 또는 CSV 두 개 중 하나만 입력 원본으로 선택한다. review_id와 관리 열은 유지하고 사람 입력 칸만 편집한다.

actual_present는 yes/no/uncertain이다. 감성 열은 선택할 열에만 yes를 입력한다. actual_present=yes이면 하나 이상 필요하고 sentiment_uncertain=yes이면 다른 감성은 비운다. actual_present=no/uncertain이면 감성 열을 모두 비운다. note는 선택이다.

후보에 없는 속성은 같은 리뷰의 additional 행에 18개 속성 중 하나를 입력한다. 두 행이 부족하면 행을 복사하고 audit_id는 비운다. 가져오기 코드가 관리 ID를 만든다. 모든 원문과 18개 속성을 확인한 뒤 review_checked=yes를 입력한다.

완료 파일은 원본을 덮어쓰지 말고 {incoming} 아래 새 이름으로 업로드한다.

## 단계별 명령

    cd <project_root>
    source .venv/bin/activate
    python scripts/human_audit_checkpoint3_v2.py prepare
    python scripts/human_audit_checkpoint3_v2.py freeze-rules --private-root "{private}" --version RULES_V1 --approved-by "검토자" --change-reason "초기 승인" --confirm-reviewed
    python scripts/human_audit_checkpoint3_v2.py import-responses --private-root "{private}" --source-format xlsx --workbook "{incoming / 'completed_truth_audit.xlsx'}"
    python scripts/human_audit_checkpoint3_v2.py import-responses --private-root "{private}" --source-format csv --truth "{incoming / 'completed_candidate_truth_sheet.csv'}" --checklist "{incoming / 'completed_review_checklist.csv'}"
    python scripts/human_audit_checkpoint3_v2.py freeze-truth --private-root "{private}" --staging-manifest "STAGING_MANIFEST_PATH" --confirm-reviewed
    python scripts/human_audit_checkpoint3_v2.py generate-stage2 --private-root "{private}"
    python scripts/recalculate_human_audited_metrics_v2.py --private-root "{private}" --preferences "COMPLETED_PREFERENCES.csv" --claims "COMPLETED_CLAIMS.csv"

각 명령은 다음 단계를 자동 실행하지 않는다. 규칙, staging, 정답, 2단계 판정마다 사람 확인이 필요하다.
"""


def create_workbook(path: Path, truth_rows: list[dict], checklist_rows: list[dict], guide_text: str) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    workbook = Workbook()
    truth = workbook.active
    truth.title = "정답 작성"
    truth.append(TRUTH_FIELDS)
    for row in truth_rows:
        truth.append([row[field] for field in TRUTH_FIELDS])
    checklist = workbook.create_sheet("리뷰 확인")
    checklist.append(CHECKLIST_FIELDS)
    for row in checklist_rows:
        checklist.append([row[field] for field in CHECKLIST_FIELDS])
    guide = workbook.create_sheet("작성 안내")
    for line in guide_text.splitlines():
        guide.append([line])
    for sheet in (truth, checklist):
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="D9EAF7")
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    for field in ("actual_present", *SENTIMENT_COLUMNS, "note"):
        column = TRUTH_FIELDS.index(field) + 1
        for row in range(2, len(truth_rows) + 2):
            truth.cell(row, column).fill = PatternFill("solid", fgColor="FFF2CC")
    for field in ("review_checked", "legacy_material_seen", "note"):
        column = CHECKLIST_FIELDS.index(field) + 1
        for row in range(2, len(checklist_rows) + 2):
            checklist.cell(row, column).fill = PatternFill("solid", fgColor="FFF2CC")
    present = DataValidation(type="list", formula1='"yes,no,uncertain"', allow_blank=True)
    yes = DataValidation(type="list", formula1='"yes"', allow_blank=True)
    aspect = DataValidation(type="list", formula1='"'+",".join(ASPECTS)+'"', allow_blank=True)
    for validation in (present, yes, aspect):
        truth.add_data_validation(validation)
    present.add(f"H2:H{len(truth_rows)+1}")
    for column in "IJKL":
        yes.add(f"{column}2:{column}{len(truth_rows)+1}")
    aspect.add(f"F2:F{len(truth_rows)+1}")
    checked = DataValidation(type="list", formula1='"yes"', allow_blank=True)
    legacy = DataValidation(type="list", formula1='"yes,no,uncertain"', allow_blank=True)
    checklist.add_data_validation(checked)
    checklist.add_data_validation(legacy)
    checked.add(f"E2:E{len(checklist_rows)+1}")
    legacy.add(f"F2:F{len(checklist_rows)+1}")
    truth.column_dimensions["E"].width = 70
    truth.column_dimensions["G"].width = 55
    checklist.column_dimensions["C"].width = 70
    guide.column_dimensions["A"].width = 120
    for cell in guide["A"]:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    workbook.save(path)


def prepare() -> dict:
    private, public = fresh_roots()
    private.mkdir(parents=True)
    public.mkdir(parents=True)
    (private / "incoming").mkdir()
    config = load_config(CONFIG)
    dataset = load_dataset(config)
    selected = select_reviews(config, dataset)
    name = config["product"]["canonical_name"]
    fewshot_ids = ["34851", "34859"]
    fewshot_names = {canonical_name(dataset["records"][rid].get("ProductName")) for rid in fewshot_ids}
    smoke_names = {canonical_name(dataset["records"][row["review_id"]].get("ProductName")) for row in selected["train_smoke"]}
    if fewshot_names != {name} or smoke_names != {name}:
        raise ValueError("few-shot or smoke product group mismatch")
    truth_rows, checklist_rows, quote_stats = build_templates(config, selected)
    write_new(private / "codebook.md", codebook())
    write_new(private / "scoring_rules.md", scoring_rules())
    write_new(private / "audit_instructions.md", instructions(private))
    rule_paths = [private / "codebook.md", private / "scoring_rules.md"]
    rule_hash = bundle_hash(rule_paths)
    atomic_json(private / "rules_manifest.json", {
        "schema_version": SCHEMA_VERSION, "state": "draft", "draft_version": DRAFT_VERSION,
        "draft_bundle_sha256": rule_hash, "files": {p.name: sha256_file(p) for p in rule_paths},
        "human_approved": False, "frozen_at_utc": None,
        "official_individual_aspect_definitions": "not_confirmed",
    })
    write_csv(private / "candidate_truth_sheet.csv", truth_rows, TRUTH_FIELDS)
    write_csv(private / "review_checklist.csv", checklist_rows, CHECKLIST_FIELDS)
    write_new(private / "candidate_truth_sheet.md", "# 1단계 후보 정답 작성표\n\n" + table(TRUTH_FIELDS, truth_rows) + "\n")
    write_new(private / "review_checklist.md", "# 리뷰 전체 확인표\n\n" + table(CHECKLIST_FIELDS, checklist_rows) + "\n")
    create_workbook(private / "truth_audit_workbook.xlsx", truth_rows, checklist_rows, instructions(private))
    write_new(LEGACY / "README.md", "gold와 모델 판정이 노출되는 구버전입니다. 새로운 기준 정답 작성에는 사용하지 마세요.\n")
    source_hashes = {
        "blind_mapping.json": sha256_file(BLIND), "claim_blind_mapping.json": sha256_file(CLAIM_BLIND),
        "7b_validation": sha256_file(VAL7), "14b_validation": sha256_file(VAL14),
        "metrics_7b": sha256_file(METRICS7), "metrics_14b": sha256_file(METRICS14),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION, "state": "prepared_waiting_for_human",
        "created_at_utc": now(), "private_root": str(private.relative_to(ROOT)),
        "public_root": str(public.relative_to(ROOT)), "product_proxy_id": config["product"]["proxy_id"],
        "canonical_masked_product_name": name, "report_wording": "동일 마스킹 상품명 그룹의 리포트",
        "fewshot_review_ids": fewshot_ids, "fewshot_product_names": sorted(fewshot_names),
        "train_smoke_review_ids": [row["review_id"] for row in selected["train_smoke"]],
        "train_smoke_product_names": sorted(smoke_names), "dev_review_count": 32,
        "candidate_row_count": 103, "blank_additional_row_count": 64,
        "checklist_row_count": 32, "quote_position_counts": quote_stats,
        "rules_draft_version": DRAFT_VERSION, "rules_draft_sha256": rule_hash,
        "rules_human_approved": False, "truth_frozen": False, "stage2_generated": False,
        "corrected_metrics_calculated": False, "source_hashes": source_hashes,
        "llm_calls": 0, "test_used": False,
    }
    atomic_json(private / "preparation_manifest.json", manifest)
    atomic_json(public / "preparation_summary.json", {k: v for k, v in manifest.items() if k != "source_hashes"})
    write_new(public / "preparation_summary.md", "\n".join([
        "# 체크포인트 3.5 v2 준비 결과", "", "- 상태: prepared_waiting_for_human",
        "- 대상: 동일 마스킹 상품명 그룹의 Dev 리뷰 32건", "- 기존 후보: 103행",
        "- 빈 추가 행: 64행", f"- 규칙 draft: {DRAFT_VERSION} / {rule_hash}",
        "- 18개 속성명과 라벨 필드는 공식 데이터에서 확인했으나 개별 속성 서술 정의는 공식 정의 미확인이다.",
        "- 동일 상품명 그룹의 Train 리뷰로 프롬프트를 개발하고 별도의 Dev 리뷰로 평가했다. 새로운 상품에 대한 일반화 성능은 아직 확인하지 않았다.",
        "- 실상품 동일성이 미확인되어 동일 마스킹 상품명 그룹의 리포트로 표현한다.",
        "- 사람 확인, 규칙 동결, 정답 동결: 미실행", "- 실제 2단계 자료: 미생성",
        "- 실제 보정 지표: 미계산", "- LLM 추가 호출: 0회", "- Test 접근: 없음",
    ]) + "\n")
    return manifest


def active_rules(private: Path) -> dict:
    path = private / "active_rules.json"
    if not path.exists():
        raise RuntimeError("rules are not frozen; explicit human review and freeze-rules are required")
    value = json.loads(path.read_text(encoding="utf-8"))
    snapshot = ROOT / value["snapshot_root"]
    if bundle_hash([snapshot / "codebook.md", snapshot / "scoring_rules.md"]) != value["rules_bundle_sha256"]:
        raise RuntimeError("frozen rules hash mismatch")
    return value


def freeze_rules(private: Path, version: str, reviewer: str, reason: str, confirmed: bool) -> dict:
    if not confirmed or not all(value.strip() for value in (version, reviewer, reason)):
        raise ValueError("version, reviewer, reason and --confirm-reviewed are required")
    draft = json.loads((private / "rules_manifest.json").read_text(encoding="utf-8"))
    paths = [private / "codebook.md", private / "scoring_rules.md"]
    current = bundle_hash(paths)
    draft_changed = current != draft["draft_bundle_sha256"]
    if draft_changed and version == draft["draft_version"]:
        raise ValueError("changed rules require a new version distinct from the original draft version")
    snapshot = private / "frozen_rules" / f"{version}_{current[:12]}"
    if snapshot.exists():
        raise FileExistsError(f"rules snapshot exists: {snapshot}")
    snapshot.mkdir(parents=True)
    for path in paths + [private / "audit_instructions.md"]:
        shutil.copy2(path, snapshot / path.name)
    value = {
        "schema_version": SCHEMA_VERSION, "state": "frozen", "rules_version": version,
        "rules_bundle_sha256": current, "approved_by": reviewer, "change_reason": reason,
        "original_draft_sha256": draft["draft_bundle_sha256"],
        "draft_changed_before_freeze": draft_changed,
        "frozen_at_utc": now(), "snapshot_root": str(snapshot.relative_to(ROOT)),
    }
    atomic_json(snapshot / "rules_freeze_manifest.json", value)
    atomic_json(private / "active_rules.json", value)
    with (private / "rules_freeze_history.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    return value


def sentiment_selection(row: dict) -> list[str]:
    result = []
    for field, sentiment in SENTIMENT_COLUMNS.items():
        value = str(row.get(field, "")).strip()
        if value not in {"", "yes"}:
            raise ValueError(f"{row.get('audit_id')}: {field} must be yes or blank")
        if value == "yes":
            result.append(sentiment)
    if "uncertain" in result and len(result) > 1:
        raise ValueError(f"{row.get('audit_id')}: uncertain cannot be combined with other sentiments")
    if len(result) != len(set(result)):
        raise ValueError(f"{row.get('audit_id')}: duplicate sentiment")
    return result


def normalize_truth(rows: list[dict], require_complete: bool) -> list[dict]:
    output, seen_ids, seen_keys = [], set(), set()
    imported_count: Counter[str] = Counter()
    for row in rows:
        check_schema(row)
        row_type = row.get("row_type", "").strip()
        review_id = str(row.get("review_id", "")).strip()
        aspect = row.get("aspect", "").strip()
        present = row.get("actual_present", "").strip()
        sentiments = sentiment_selection(row)
        if row_type not in {"candidate", "additional"}:
            raise ValueError(f"invalid row_type: {row_type}")
        unused = row_type == "additional" and not any(
            [aspect, present, *sentiments, row.get("note", "").strip()]
        )
        if unused:
            continue
        if aspect not in ASPECTS:
            raise ValueError(f"{review_id}: invalid aspect {aspect!r}")
        if present not in {"yes", "no", "uncertain"}:
            if require_complete or row_type == "additional":
                raise ValueError(f"{review_id}/{aspect}: actual_present incomplete")
            continue
        if present == "yes" and not sentiments:
            raise ValueError(f"{review_id}/{aspect}: yes requires a sentiment")
        if present in {"no", "uncertain"} and sentiments:
            raise ValueError(f"{review_id}/{aspect}: no or uncertain requires blank sentiment columns")
        audit_id = row.get("audit_id", "").strip()
        if row_type == "candidate":
            expected = f"candidate:{review_id}:{aspect}"
            if audit_id != expected:
                raise ValueError(f"candidate management ID mismatch: {audit_id}")
        elif not audit_id:
            imported_count[review_id] += 1
            audit_id = f"additional:{review_id}:imported:{imported_count[review_id]:03d}"
        key = (review_id, aspect)
        if audit_id in seen_ids or key in seen_keys:
            raise ValueError(f"duplicate audit ID or review/aspect: {audit_id}, {key}")
        seen_ids.add(audit_id)
        seen_keys.add(key)
        output.append({
            "schema_version": SCHEMA_VERSION, "audit_id": audit_id, "review_id": review_id,
            "aspect": aspect, "actual_present": present,
            "actual_sentiments": json.dumps(sentiments if present == "yes" else [], ensure_ascii=False),
            "note": row.get("note", ""), "added_by_human": "yes" if row_type == "additional" else "no",
        })
    return output


def validate_normalized_sentiments(row: dict) -> list[str]:
    sentiments = json.loads(row["actual_sentiments"])
    if not isinstance(sentiments, list) or any(not isinstance(value, str) for value in sentiments):
        raise ValueError("actual_sentiments must be a JSON string array")
    if len(sentiments) != len(set(sentiments)):
        raise ValueError("duplicate sentiment in actual_sentiments")
    if not set(sentiments) <= POLARITIES | {"uncertain"}:
        raise ValueError("invalid sentiment in actual_sentiments")
    if "uncertain" in sentiments and len(sentiments) > 1:
        raise ValueError("uncertain cannot be combined with another sentiment")
    if row["actual_present"] == "yes" and not sentiments:
        raise ValueError("present=yes requires a sentiment")
    if row["actual_present"] in {"no", "uncertain"} and sentiments:
        raise ValueError("present=no/uncertain requires an empty sentiment array")
    return sentiments


def validate_checklist(rows: list[dict], expected_ids: set[str], complete: bool) -> None:
    ids = []
    for row in rows:
        check_schema(row)
        review_id = str(row.get("review_id", "")).strip()
        ids.append(review_id)
        allowed_checked = {"yes"} if complete else {"", "yes"}
        if row.get("review_checked", "").strip() not in allowed_checked:
            raise ValueError(f"{review_id}: review_checked must be yes")
        if row.get("legacy_material_seen", "").strip() not in {"", "yes", "no", "uncertain"}:
            raise ValueError(f"{review_id}: invalid legacy_material_seen")
    if len(ids) != len(set(ids)) or set(ids) != expected_ids:
        raise ValueError("checklist must contain exactly the frozen 32 review IDs")


def read_workbook(path: Path) -> tuple[list[dict], list[dict]]:
    from openpyxl import load_workbook
    workbook = load_workbook(path, data_only=False)
    def extract(name: str, expected: list[str]) -> list[dict]:
        if name not in workbook.sheetnames:
            raise ValueError(f"missing workbook sheet: {name}")
        sheet = workbook[name]
        headers = [str(cell.value or "") for cell in sheet[1]]
        if headers != expected:
            raise ValueError(f"{name} headers differ from the v2 template")
        rows = []
        for values in sheet.iter_rows(min_row=2, values_only=True):
            row = {key: "" if value is None else str(value) for key, value in zip(headers, values)}
            if any(row.values()):
                rows.append(row)
        return rows
    return extract("정답 작성", TRUTH_FIELDS), extract("리뷰 확인", CHECKLIST_FIELDS)


def verify_candidate_identity(private: Path, rows: list[dict]) -> set[str]:
    template = read_csv(private / "candidate_truth_sheet.csv")
    expected = {
        row["audit_id"]: (row["review_id"], row["original_text"], row["aspect"], row["candidate_quotes"])
        for row in template if row["row_type"] == "candidate"
    }
    incoming = {
        row["audit_id"]: (row["review_id"], row["original_text"], row["aspect"], row["candidate_quotes"])
        for row in rows if row.get("row_type") == "candidate"
    }
    if incoming != expected:
        raise ValueError("candidate rows or protected values changed")
    ids = {row["review_id"] for row in template}
    if any(row.get("review_id") not in ids for row in rows):
        raise ValueError("input contains a review outside the frozen 32")
    return ids


def import_responses(
    private: Path, source_format: str, truth: Path | None,
    checklist: Path | None, workbook: Path | None,
) -> dict:
    if source_format == "csv":
        if not truth or not checklist or workbook:
            raise ValueError("CSV requires --truth and --checklist only")
        truth_rows, checklist_rows, source_files = read_csv(truth), read_csv(checklist), [truth, checklist]
    elif source_format == "xlsx":
        if not workbook or truth or checklist:
            raise ValueError("XLSX requires --workbook only")
        truth_rows, checklist_rows = read_workbook(workbook)
        source_files = [workbook]
    else:
        raise ValueError("source format must be csv or xlsx")
    ids = verify_candidate_identity(private, truth_rows)
    validate_checklist(checklist_rows, ids, complete=False)
    normalized = normalize_truth(truth_rows, require_complete=False)
    stage = private / "staging" / f"{stamp()}_{source_format}"
    if stage.exists():
        raise FileExistsError(f"staging path exists: {stage}")
    stage.mkdir(parents=True)
    copies = []
    for source in source_files:
        destination = stage / ("source_" + source.name)
        shutil.copy2(source, destination)
        copies.append(destination)
    write_csv(stage / "normalized_truth.csv", normalized, NORMALIZED_FIELDS)
    write_csv(stage / "normalized_checklist.csv", checklist_rows, CHECKLIST_FIELDS)
    value = {
        "schema_version": SCHEMA_VERSION, "state": "staged_not_frozen",
        "source_format": source_format, "created_at_utc": now(),
        "source_files": {path.name: sha256_file(path) for path in copies},
        "normalized_truth_sha256": sha256_file(stage / "normalized_truth.csv"),
        "normalized_checklist_sha256": sha256_file(stage / "normalized_checklist.csv"),
        "staging_root": str(stage.relative_to(ROOT)),
    }
    atomic_json(stage / "staging_manifest.json", value)
    return value


def verify_stage_hashes(manifest: dict, stage: Path) -> None:
    if sha256_file(stage / "normalized_truth.csv") != manifest["normalized_truth_sha256"]:
        raise RuntimeError("normalized truth hash mismatch")
    if sha256_file(stage / "normalized_checklist.csv") != manifest["normalized_checklist_sha256"]:
        raise RuntimeError("normalized checklist hash mismatch")
    for name, digest in manifest["source_files"].items():
        if sha256_file(stage / name) != digest:
            raise RuntimeError(f"staged source hash mismatch: {name}")


def freeze_truth(private: Path, manifest_path: Path, confirmed: bool) -> dict:
    if not confirmed:
        raise ValueError("--confirm-reviewed is required")
    rules = active_rules(private)
    stage_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if stage_manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("staging schema mismatch")
    stage = ROOT / stage_manifest["staging_root"]
    verify_stage_hashes(stage_manifest, stage)
    normalized = read_csv(stage / "normalized_truth.csv")
    checklist = read_csv(stage / "normalized_checklist.csv")
    template = read_csv(private / "candidate_truth_sheet.csv")
    ids = {row["review_id"] for row in template}
    expected = {(row["review_id"], row["aspect"]) for row in template if row["row_type"] == "candidate"}
    actual = {(row["review_id"], row["aspect"]) for row in normalized}
    if not expected <= actual:
        raise ValueError(f"candidate judgments incomplete: {sorted(expected - actual)[:5]}")
    validate_checklist(checklist, ids, complete=True)
    if len(actual) != len(normalized):
        raise ValueError("duplicate normalized review/aspect")
    for row in normalized:
        check_schema(row)
        validate_normalized_sentiments(row)
    truth_hash = sha256_file(stage / "normalized_truth.csv")
    snapshot = private / "frozen_truth" / f"{stamp()}_{truth_hash[:12]}"
    if snapshot.exists():
        raise FileExistsError(f"truth snapshot exists: {snapshot}")
    shutil.copytree(stage, snapshot)
    value = {
        "schema_version": SCHEMA_VERSION, "state": "truth_frozen", "frozen_at_utc": now(),
        "rules_version": rules["rules_version"], "rules_bundle_sha256": rules["rules_bundle_sha256"],
        "snapshot_root": str(snapshot.relative_to(ROOT)),
        "normalized_truth_sha256": sha256_file(snapshot / "normalized_truth.csv"),
        "normalized_checklist_sha256": sha256_file(snapshot / "normalized_checklist.csv"),
        "source_files": stage_manifest["source_files"],
    }
    atomic_json(snapshot / "truth_freeze_manifest.json", value)
    atomic_json(private / "active_truth.json", value)
    return value


def active_truth(private: Path) -> tuple[dict, Path]:
    path = private / "active_truth.json"
    if not path.exists():
        raise RuntimeError("truth is not frozen; stage2 generation and recalculation are blocked")
    value = json.loads(path.read_text(encoding="utf-8"))
    rules = active_rules(private)
    if (value["rules_version"], value["rules_bundle_sha256"]) != (
        rules["rules_version"], rules["rules_bundle_sha256"]
    ):
        raise RuntimeError("truth rules version or hash mismatch")
    snapshot = ROOT / value["snapshot_root"]
    if sha256_file(snapshot / "normalized_truth.csv") != value["normalized_truth_sha256"]:
        raise RuntimeError("frozen truth hash mismatch")
    if sha256_file(snapshot / "normalized_checklist.csv") != value["normalized_checklist_sha256"]:
        raise RuntimeError("frozen checklist hash mismatch")
    return value, snapshot


def output_summary(rows: list[dict]) -> str:
    values = [
        f"{row['aspect']}:{row['sentiment']} quote={row['llm_quote']} detail={row['detail']}"
        for row in sorted(rows, key=lambda item: (item["aspect"], item["sentiment"], item["llm_quote"]))
    ]
    return " || ".join(values) or "(no findings)"


def make_stage2_workbook(path: Path, preferences: list[dict], claims: list[dict]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    workbook = Workbook()
    pref = workbook.active
    pref.title = "A-B 선호도"
    pref_fields, claim_fields = list(preferences[0]), list(claims[0])
    pref.append(pref_fields)
    for row in preferences:
        pref.append([row[key] for key in pref_fields])
    claim = workbook.create_sheet("판매자 주장")
    claim.append(claim_fields)
    for row in claims:
        claim.append([row[key] for key in claim_fields])
    guide = workbook.create_sheet("작성 안내")
    guide.append(["정답 동결 후 검토합니다. 실제 모델명, 크기, 성능, 실행 환경은 표시하지 않습니다."])
    for sheet in (pref, claim):
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    pref_validation = DataValidation(type="list", formula1='"A,B,tie,neither,uncertain"', allow_blank=True)
    pref.add_data_validation(pref_validation)
    pref_validation.add(f"F2:F{len(preferences)+1}")
    support = DataValidation(type="list", formula1='"yes,partial,no,uncertain"', allow_blank=True)
    verdict = DataValidation(type="list", formula1='"approve,revise,reject,uncertain"', allow_blank=True)
    claim.add_data_validation(support)
    claim.add_data_validation(verdict)
    support.add(f"J2:K{len(claims)+1}")
    verdict.add(f"L2:L{len(claims)+1}")
    workbook.save(path)


def generate_stage2(private: Path) -> dict:
    truth, _ = active_truth(private)
    output = private / "stage2"
    if output.exists():
        raise FileExistsError("stage2 exists; refusing to overwrite")
    output.mkdir()
    mapping = json.loads(BLIND.read_text(encoding="utf-8"))["reviews"]
    claim_mapping = json.loads(CLAIM_BLIND.read_text(encoding="utf-8"))["claims"]
    by7, by14 = grouped(read_csv(VAL7)), grouped(read_csv(VAL14))
    selected = json.loads((ROOT / "models/llm_insight_prototype/selected_inputs.json").read_text(encoding="utf-8"))["dev"]
    review_text = {row["review_id"]: row["text"] for row in selected}
    if set(mapping) != set(review_text):
        raise ValueError("existing blind mapping differs from frozen Dev input")
    preferences = []
    for review_id in sorted(mapping, key=int):
        assignment = mapping[review_id]
        rows_a = by7[review_id] if assignment["model_a"] == "qwen2.5:7b" else by14[review_id]
        rows_b = by7[review_id] if assignment["model_b"] == "qwen2.5:7b" else by14[review_id]
        preferences.append({
            "schema_version": SCHEMA_VERSION, "review_id": review_id,
            "original_text": review_text[review_id], "model_a_output": output_summary(rows_a),
            "model_b_output": output_summary(rows_b), "preferred_output": "", "note": "",
        })
    source = {(row["model"], row["issue_id"]): row for row in read_csv(SELLER)}
    claims = []
    for code in sorted(claim_mapping):
        row = source[(claim_mapping[code]["model"], claim_mapping[code]["source_issue_id"])]
        claims.append({
            "schema_version": SCHEMA_VERSION, "claim_code": code, "aspect": row["aspect"],
            "sentiment": row["sentiment"], "detail": row["detail"], "observation": row["observation"],
            "suggestion": row["suggestion"], "evidence_quote": row["evidence_quotes"],
            "mention_count": row["mention_count"], "evidence_supported": "",
            "suggestion_reasonable": "", "verdict": "", "revised_text": "", "note": "",
        })
    write_csv(output / "review_preference_audit_v2.csv", preferences, list(preferences[0]))
    write_csv(output / "seller_claim_audit_v2.csv", claims, list(claims[0]))
    write_new(output / "review_preference_audit_v2.md", "# A/B 선호도\n\n" + table(list(preferences[0]), preferences) + "\n")
    write_new(output / "seller_claim_audit_v2.md", "# 판매자 주장 검토\n\n" + table(list(claims[0]), claims) + "\n")
    make_stage2_workbook(output / "stage2_audit_workbook.xlsx", preferences, claims)
    value = {
        "schema_version": SCHEMA_VERSION, "state": "stage2_waiting_for_human",
        "truth_sha256": truth["normalized_truth_sha256"], "review_count": 32, "claim_count": 10,
        "blind_mapping_sha256": sha256_file(BLIND), "claim_blind_mapping_sha256": sha256_file(CLAIM_BLIND),
        "preference_template_sha256": sha256_file(output / "review_preference_audit_v2.csv"),
        "claim_template_sha256": sha256_file(output / "seller_claim_audit_v2.csv"),
        "human_fields_prefilled": False,
    }
    atomic_json(output / "stage2_manifest.json", value)
    return value


def metric(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def evaluate_source(truth_rows: list[dict], triples: set[tuple[str, str, str]]) -> dict:
    truth = {(row["review_id"], row["aspect"]): row for row in truth_rows}
    source_keys = {(rid, aspect) for rid, aspect, _ in triples}
    if source_keys - set(truth):
        raise ValueError(f"source keys outside adjudicated union: {sorted(source_keys-set(truth))[:5]}")
    presence_excluded = {key for key, row in truth.items() if row["actual_present"] == "uncertain"}
    human_presence = {key for key, row in truth.items() if row["actual_present"] == "yes"} - presence_excluded
    source_presence = source_keys - presence_excluded
    presence = metric(
        len(human_presence & source_presence),
        len(source_presence - human_presence),
        len(human_presence - source_presence),
    )
    sentiment_excluded, human_triples = set(presence_excluded), set()
    for key, row in truth.items():
        sentiments = set(json.loads(row["actual_sentiments"]))
        if row["actual_present"] == "yes" and sentiments == {"uncertain"}:
            sentiment_excluded.add(key)
        elif row["actual_present"] == "yes":
            human_triples |= {(key[0], key[1], sentiment) for sentiment in sentiments}
    source_eval = {triple for triple in triples if (triple[0], triple[1]) not in sentiment_excluded}
    human_eval = {triple for triple in human_triples if (triple[0], triple[1]) not in sentiment_excluded}
    sentiment = metric(
        len(source_eval & human_eval), len(source_eval - human_eval), len(human_eval - source_eval)
    )
    matched = (human_presence & source_presence) - sentiment_excluded
    auxiliary_source = {triple for triple in source_eval if (triple[0], triple[1]) in matched}
    correct = auxiliary_source & human_eval
    return {
        "aspect_presence_micro": presence, "aspect_sentiment_micro": sentiment,
        "auxiliary_matched_predicted_sentiment_in_human_set": {
            "rate": len(correct) / len(auxiliary_source) if auxiliary_source else None,
            "numerator": len(correct), "denominator": len(auxiliary_source),
            "unit": "unique predicted review_id/aspect/sentiment combinations on matched human-certain keys",
            "primary_metric": False,
        },
        "coverage": {
            "adjudicated_review_aspect_count": len(truth),
            "presence_evaluable_review_aspect_count": len(truth) - len(presence_excluded),
            "presence_excluded_uncertain_count": len(presence_excluded),
            "sentiment_evaluable_human_combination_count": len(human_eval),
            "sentiment_excluded_review_aspect_count": len(sentiment_excluded),
            "source_combinations_excluded_by_uncertain": len(triples - source_eval),
        },
    }


def validate_stage2(preferences: list[dict], claims: list[dict]) -> None:
    if len(preferences) != 32 or len({row["review_id"] for row in preferences}) != 32:
        raise ValueError("preferences must contain 32 unique reviews")
    for row in preferences:
        check_schema(row)
        if row.get("preferred_output", "").strip() not in {"A", "B", "tie", "neither", "uncertain"}:
            raise ValueError(f"incomplete preference: {row.get('review_id')}")
    if len(claims) != 10 or len({row["claim_code"] for row in claims}) != 10:
        raise ValueError("claims must contain 10 unique codes")
    for row in claims:
        check_schema(row)
        if row.get("evidence_supported", "").strip() not in {"yes", "partial", "no", "uncertain"}:
            raise ValueError(f"incomplete evidence: {row.get('claim_code')}")
        if row.get("suggestion_reasonable", "").strip() not in {"yes", "partial", "no", "uncertain"}:
            raise ValueError(f"incomplete suggestion: {row.get('claim_code')}")
        verdict = row.get("verdict", "").strip()
        if verdict not in {"approve", "revise", "reject", "uncertain"}:
            raise ValueError(f"incomplete verdict: {row.get('claim_code')}")
        if verdict == "revise" and not row.get("revised_text", "").strip():
            raise ValueError(f"revise requires text: {row.get('claim_code')}")


def verify_stage2_identity(private: Path, preferences: list[dict], claims: list[dict]) -> None:
    pref_template = read_csv(private / "stage2/review_preference_audit_v2.csv")
    claim_template = read_csv(private / "stage2/seller_claim_audit_v2.csv")
    pref_human = {"preferred_output", "note"}
    claim_human = {"evidence_supported", "suggestion_reasonable", "verdict", "revised_text", "note"}
    expected_pref = {
        row["review_id"]: {key: value for key, value in row.items() if key not in pref_human}
        for row in pref_template
    }
    actual_pref = {
        row["review_id"]: {key: value for key, value in row.items() if key not in pref_human}
        for row in preferences
    }
    expected_claim = {
        row["claim_code"]: {key: value for key, value in row.items() if key not in claim_human}
        for row in claim_template
    }
    actual_claim = {
        row["claim_code"]: {key: value for key, value in row.items() if key not in claim_human}
        for row in claims
    }
    if actual_pref != expected_pref or actual_claim != expected_claim:
        raise ValueError("stage2 protected fields differ from generated templates")


def source_sets(config: dict, ids: set[str]) -> dict[str, set[tuple[str, str, str]]]:
    gold = load_gold_frame(config, "dev")
    result = {"gold": {
        (row["review_id"], row["aspect"], row["aspect_sentiment"])
        for row in gold[gold["review_id"].isin(ids)].to_dict("records")
    }}
    for name, path in (("qwen2.5:7b", VAL7), ("qwen2.5:14b", VAL14)):
        result[name] = {
            (row["review_id"], row["aspect"], row["sentiment"]) for row in read_csv(path)
            if row["review_id"] in ids and row["validation_status"] in VALID_STATUSES
        }
    return result


def preference_analysis(rows: list[dict], mapping: dict) -> dict:
    overall, groups = Counter(), {
        "14b_was_A": {"total": 0, "choices": Counter()},
        "7b_was_A": {"total": 0, "choices": Counter()},
    }
    for row in rows:
        assignment, choice = mapping[row["review_id"]], row["preferred_output"]
        if choice == "A":
            overall[assignment["model_a"]] += 1
        elif choice == "B":
            overall[assignment["model_b"]] += 1
        else:
            overall[choice] += 1
        group = "14b_was_A" if assignment["model_a"] == "qwen2.5:14b" else "7b_was_A"
        groups[group]["total"] += 1
        groups[group]["choices"][choice] += 1
    formatted = {}
    for name, value in groups.items():
        denominator = value["total"]
        formatted[name] = {
            "denominator": denominator, "choice_counts": dict(value["choices"]),
            "choice_rates": {key: count / denominator for key, count in value["choices"].items()},
        }
    return {
        "overall": dict(overall), "position_subgroups": formatted,
        "caution": "Small position subgroups; choice frequencies alone do not establish position bias.",
    }


def recalculate(private: Path, preferences_path: Path, claims_path: Path) -> dict:
    truth_manifest, snapshot = active_truth(private)
    stage2_path = private / "stage2/stage2_manifest.json"
    if not stage2_path.exists():
        raise RuntimeError("stage2 has not been generated")
    stage2 = json.loads(stage2_path.read_text(encoding="utf-8"))
    if stage2["truth_sha256"] != truth_manifest["normalized_truth_sha256"]:
        raise RuntimeError("stage2 truth hash mismatch")
    preferences, claims = read_csv(preferences_path), read_csv(claims_path)
    validate_stage2(preferences, claims)
    verify_stage2_identity(private, preferences, claims)
    completed_hashes = {
        preferences_path.name: sha256_file(preferences_path),
        claims_path.name: sha256_file(claims_path),
    }
    if sha256_file(BLIND) != stage2["blind_mapping_sha256"]:
        raise RuntimeError("existing review blind mapping hash changed")
    if sha256_file(CLAIM_BLIND) != stage2["claim_blind_mapping_sha256"]:
        raise RuntimeError("existing claim blind mapping hash changed")
    mapping = json.loads(BLIND.read_text(encoding="utf-8"))["reviews"]
    claim_mapping = json.loads(CLAIM_BLIND.read_text(encoding="utf-8"))["claims"]
    if {row["review_id"] for row in preferences} != set(mapping):
        raise ValueError("preference IDs differ from existing blind mapping")
    if {row["claim_code"] for row in claims} != set(claim_mapping):
        raise ValueError("claim codes differ from existing mapping")
    truth_rows = read_csv(snapshot / "normalized_truth.csv")
    for row in truth_rows:
        check_schema(row)
        validate_normalized_sentiments(row)
    sources = source_sets(load_config(CONFIG), {row["review_id"] for row in truth_rows})
    corrected = {name: evaluate_source(truth_rows, value) for name, value in sources.items()}
    claim_counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for row in claims:
        model = claim_mapping[row["claim_code"]]["model"]
        for field in ("evidence_supported", "suggestion_reasonable", "verdict"):
            claim_counts[model][field][row[field]] += 1
    output = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_name": "후보 합집합 + 사람 추가 항목 기준 보정 평가",
        "single_reviewer_limitation": True, "truth_freeze_manifest": truth_manifest,
        "completed_input_hashes": completed_hashes,
        "original_gold_based_model_metrics": {
            "qwen2.5:7b": json.loads(METRICS7.read_text(encoding="utf-8")),
            "qwen2.5:14b": json.loads(METRICS14.read_text(encoding="utf-8")),
        },
        "human_truth_based_metrics": corrected,
        "preference_analysis": preference_analysis(preferences, mapping),
        "seller_claim_review": {
            model: {field: dict(counts) for field, counts in fields.items()}
            for model, fields in claim_counts.items()
        },
        "wording": "사람 판정 대비 gold 불일치",
        "automatic_dev_metrics_overwritten": False, "test_used": False,
    }
    public_name = private.name.replace("human_audit_checkpoint3_v2", "checkpoint_3_5_v2")
    public = ROOT / "reports/llm_insight_prototype" / public_name
    atomic_json(public / "human_corrected_metrics_v2.json", output)
    display = lambda value: "N/A" if value is None else f"{value:.4f}"
    lines = [
        "# 후보 합집합 + 사람 추가 항목 기준 보정 평가", "",
        "단일 검토자 판정이며 기존 gold 기준 표와 사람 정답 기준 표의 정답 및 uncertain 평가 범위는 다를 수 있다.",
        "", "## 기존 gold 기준 모델 점수", "",
        "| 출처 | 속성 P | 속성 R | 속성 F1 | 속성×감성 P | 속성×감성 R | 속성×감성 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, saved in output["original_gold_based_model_metrics"].items():
        aspect, sentiment = saved["aspect_presence_micro"], saved["aspect_sentiment_micro"]
        lines.append(
            f"| {name} | {aspect['precision']:.4f} | {aspect['recall']:.4f} | {aspect['f1']:.4f} | "
            f"{sentiment['precision']:.4f} | {sentiment['recall']:.4f} | {sentiment['f1']:.4f} |"
        )
    lines += [
        "", "## 사람 정답 기준 gold 및 모델 점수", "",
        "| 출처 | 속성 P | 속성 R | 속성 F1 | 속성×감성 P | 속성×감성 R | 속성×감성 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, corrected_value in corrected.items():
        aspect, sentiment = corrected_value["aspect_presence_micro"], corrected_value["aspect_sentiment_micro"]
        lines.append(
            f"| {name} | {display(aspect['precision'])} | {display(aspect['recall'])} | "
            f"{display(aspect['f1'])} | {display(sentiment['precision'])} | "
            f"{display(sentiment['recall'])} | {display(sentiment['f1'])} |"
        )
    lines += [
        "", "- 표현: gold 오류율이 아니라 사람 판정 대비 gold 불일치",
        "- Accuracy와 전체 TN은 보고하지 않음", "- 0 분모는 N/A",
        "- 기존 dev_metrics.json은 수정하지 않음",
    ]
    (public / "human_corrected_metrics_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    commands = value.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    rules = commands.add_parser("freeze-rules")
    rules.add_argument("--private-root", type=Path, required=True)
    rules.add_argument("--version", required=True)
    rules.add_argument("--approved-by", required=True)
    rules.add_argument("--change-reason", required=True)
    rules.add_argument("--confirm-reviewed", action="store_true")
    imported = commands.add_parser("import-responses")
    imported.add_argument("--private-root", type=Path, required=True)
    imported.add_argument("--source-format", choices=("csv", "xlsx"), required=True)
    imported.add_argument("--truth", type=Path)
    imported.add_argument("--checklist", type=Path)
    imported.add_argument("--workbook", type=Path)
    frozen = commands.add_parser("freeze-truth")
    frozen.add_argument("--private-root", type=Path, required=True)
    frozen.add_argument("--staging-manifest", type=Path, required=True)
    frozen.add_argument("--confirm-reviewed", action="store_true")
    stage2 = commands.add_parser("generate-stage2")
    stage2.add_argument("--private-root", type=Path, required=True)
    calculated = commands.add_parser("recalculate")
    calculated.add_argument("--private-root", type=Path, required=True)
    calculated.add_argument("--preferences", type=Path, required=True)
    calculated.add_argument("--claims", type=Path, required=True)
    return value


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "prepare":
        result = prepare()
    elif args.command == "freeze-rules":
        result = freeze_rules(
            args.private_root, args.version, args.approved_by,
            args.change_reason, args.confirm_reviewed,
        )
    elif args.command == "import-responses":
        result = import_responses(
            args.private_root, args.source_format, args.truth, args.checklist, args.workbook,
        )
    elif args.command == "freeze-truth":
        result = freeze_truth(args.private_root, args.staging_manifest, args.confirm_reviewed)
    elif args.command == "generate-stage2":
        result = generate_stage2(args.private_root)
    else:
        result = recalculate(args.private_root, args.preferences, args.claims)
    print(json.dumps(result, ensure_ascii=False, indent=2))
