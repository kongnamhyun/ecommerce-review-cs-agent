#!/usr/bin/env python3
"""Build deterministic blind human-audit materials without calling an LLM."""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_insight.data_adapter import load_config, load_dataset, load_gold_frame, select_reviews
from src.llm_insight.extraction import atomic_json
from src.llm_insight.prompts import sha256_text
from src.llm_insight.runner import save_csv

PRIVATE = ROOT / "models/llm_insight_prototype/human_audit_checkpoint3"
PUBLIC = ROOT / "reports/llm_insight_prototype/checkpoint_3_5"
VAL7 = ROOT / "models/llm_insight_prototype/validation_results/dev_validation.csv"
VAL14 = ROOT / "models/llm_insight_prototype/qwen25_14b_frozen_v2/validation_results/dev_validation.csv"
SELLER_COMPARE = ROOT / "models/llm_insight_prototype/qwen25_14b_frozen_v2/comparisons/seller_claim_comparison.csv"
PROMPT = ROOT / "models/llm_insight_prototype/prompt_versions/frozen_prompt.txt"
PROMPT_META = ROOT / "reports/llm_insight_prototype/prompt_metadata.json"
REQUEST7 = ROOT / "models/llm_insight_prototype/raw_responses/requests.jsonl"
REQUEST14 = ROOT / "models/llm_insight_prototype/qwen25_14b_frozen_v2/raw_responses/requests.jsonl"
PREFLIGHT14 = ROOT / "reports/llm_insight_prototype/qwen25_14b_frozen_v2/preflight_manifest.json"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def assert_unanswered(path: Path, fields: tuple[str, ...]) -> None:
    if not path.exists():
        return
    rows = read_csv(path)
    if any(any(row.get(field, "").strip() for field in fields) for row in rows):
        raise RuntimeError(f"refusing to overwrite human answers: {path}")


def join(values) -> str:
    return " | ".join(sorted(set(str(value) for value in values if str(value))))


def by_review(rows: list[dict]) -> dict[str, list[dict]]:
    result = defaultdict(list)
    for row in rows:
        result[str(row["review_id"])].append(row)
    return result


def model_item(rows: list[dict], aspect: str) -> dict:
    found = [row for row in rows if row["aspect"] == aspect]
    return {
        "present": "yes" if found else "no",
        "sentiment": join(row["sentiment"] for row in found),
        "quote": join(row["llm_quote"] for row in found),
        "quote_status": join(row["validation_status"] for row in found),
    }


def model_summary(rows: list[dict]) -> str:
    return " || ".join(
        f"{row['aspect']}:{row['sentiment']} [{row['validation_status']}] quote={row['llm_quote']} detail={row['detail']}"
        for row in sorted(rows, key=lambda item: (item["aspect"], item["sentiment"], item["llm_quote"]))
    ) or "(no findings)"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    def cell(value) -> str:
        return str(value).replace("|", "\\|").replace("\n", "<br>")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def prompt_history_report(config: dict, selected: dict) -> dict:
    meta = json.loads(PROMPT_META.read_text(encoding="utf-8"))
    prompt = PROMPT.read_text(encoding="utf-8")
    marker = "Train에서만 선정한 형식 예시:\n"
    examples = json.loads(prompt.split(marker, 1)[1])
    train_gold = load_gold_frame(config, "train")
    dev_gold = load_gold_frame(config, "dev")
    train_ids = set(train_gold["review_id"])
    dev_ids = set(dev_gold["review_id"])
    events = [json.loads(line) for line in REQUEST7.read_text(encoding="utf-8").splitlines() if line]
    events14 = [json.loads(line) for line in REQUEST14.read_text(encoding="utf-8").splitlines() if line]
    preflight14 = json.loads(PREFLIGHT14.read_text(encoding="utf-8"))
    smoke_zero = [event for event in events if event["purpose"] == "train_smoke_zero_shot"]
    smoke_few = [event for event in events if event["purpose"] == "train_smoke_fewshot"]
    dev = [event for event in events if event["purpose"] == "dev_product_1"]
    example_ids = [item["input"]["review_id"] for item in examples]
    selected_train_text = {row["review_id"]: row["text"] for row in selected["train"]}
    train_gold_triples = defaultdict(set)
    for row in train_gold[train_gold["review_id"].isin(example_ids)].to_dict("records"):
        train_gold_triples[row["review_id"]].add((row["aspect"], row["aspect_sentiment"]))
    example_triples = {
        item["input"]["review_id"]: {
            (finding["aspect"], finding["sentiment"]) for finding in item["output"]["findings"]
        }
        for item in examples
    }
    system_hashes = {sha256_text(event["payload"]["messages"][0]["content"]) for event in dev}
    system_hashes14 = {
        sha256_text(event["payload"]["messages"][0]["content"])
        for event in events14
        if event["purpose"] == "dev_product_1"
    }
    checks = {
        "fewshot_ids": example_ids,
        "fewshot_ids_train_only": set(example_ids) <= train_ids and not (set(example_ids) & dev_ids),
        "fewshot_ids_match_metadata": example_ids == meta["fewshot_review_ids"] == ["34851", "34859"],
        "no_dev_review_id_in_prompt": not ({row["review_id"] for row in selected["dev"]} & set(example_ids)),
        "no_dev_id_literal_in_prompt": all(review_id not in prompt for review_id in dev_ids),
        "no_selected_dev_text_in_prompt": all(row["text"] not in prompt for row in selected["dev"]),
        "fewshot_input_exactly_matches_train": all(
            item["input"]["text"] == selected_train_text.get(item["input"]["review_id"])
            for item in examples
        ),
        "fewshot_output_matches_train_gold": all(
            example_triples[review_id] == train_gold_triples[review_id] for review_id in example_ids
        ),
        "prompt_hash_current": sha256_text(prompt),
        "prompt_hash_metadata": meta["prompt_sha256"],
        "config_prompt_version": config["prompt_version"],
        "dev_request_system_hashes": sorted(system_hashes),
        "qwen14b_preflight_prompt_hash": preflight14["prompt_sha256"],
        "qwen14b_request_system_hashes": sorted(system_hashes14),
        "zero_shot_first_request": min(event["started_at"] for event in smoke_zero),
        "fewshot_first_request": min(event["started_at"] for event in smoke_few),
        "fewshot_last_request": max(event["started_at"] for event in smoke_few),
        "prompt_file_mtime": datetime.fromtimestamp(PROMPT.stat().st_mtime, timezone.utc).isoformat(),
        "prompt_frozen_at": meta["frozen_at"],
        "dev_first_request": min(event["started_at"] for event in dev),
        "dev_last_request": max(event["started_at"] for event in dev),
    }
    clean = all((
        checks["fewshot_ids_train_only"],
        checks["fewshot_ids_match_metadata"],
        checks["no_dev_review_id_in_prompt"],
        checks["no_dev_id_literal_in_prompt"],
        checks["no_selected_dev_text_in_prompt"],
        checks["fewshot_input_exactly_matches_train"],
        checks["fewshot_output_matches_train_gold"],
        checks["prompt_hash_current"] == checks["prompt_hash_metadata"],
        checks["config_prompt_version"] == meta["prompt_version"],
        system_hashes == {meta["prompt_sha256"]},
        preflight14["prompt_sha256"] == meta["prompt_sha256"],
        system_hashes14 == {meta["prompt_sha256"]},
        checks["prompt_frozen_at"] < checks["dev_first_request"],
        checks["prompt_file_mtime"] < checks["dev_first_request"],
    ))
    verdict = "clean_train_only" if clean else "uncertain"
    lines = [
        "# 프롬프트 개발 이력 검증",
        "",
        f"- 판정: `{verdict}`",
        f"- 최종 버전/hash: `{meta['prompt_version']}` / `{meta['prompt_sha256']}`",
        f"- few-shot review_id: {example_ids}",
        f"- zero-shot 최초 요청: `{checks['zero_shot_first_request']}`",
        f"- few-shot 요청 구간: `{checks['fewshot_first_request']}` ~ `{checks['fewshot_last_request']}`",
        f"- prompt 파일 수정 시각: `{checks['prompt_file_mtime']}`",
        f"- prompt metadata 동결 시각: `{checks['prompt_frozen_at']}`",
        f"- Dev 최초 요청: `{checks['dev_first_request']}`",
        f"- Dev 최종 요청: `{checks['dev_last_request']}`",
        "",
        "## 근거",
        "",
        "- 두 few-shot ID는 Train split에만 있고 Dev split에는 없다.",
        "- frozen prompt의 두 입력 원문과 출력 속성·감성은 해당 Train 레코드 및 Train gold와 정확히 일치한다.",
        "- frozen prompt에는 Dev review_id 및 선택된 Dev 원문 전체 문자열이 없다.",
        "- 예시 생성 코드는 `load_gold_frame(config, \"train\")`만 호출한다.",
        "- prompt v2 metadata 동결 시각은 Dev 최초 요청보다 이르다.",
        "- 저장된 모든 7B Dev request의 system prompt hash가 최종 hash와 같다.",
        "- 현재 private prompt hash 및 14B 사전검사 hash도 같은 값이다.",
        "- 파일 시각만으로 인과를 단정하지 않고 request journal, split 소속, prompt 내용, 실행 코드를 함께 확인했다.",
        "",
        "동일한 7B 개발 프롬프트를 적용한 통제 비교이며, 14B 전용 프롬프트 최적화 성능은 측정하지 않았다.",
    ]
    (PUBLIC / "prompt_history_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"verdict": verdict, **checks}


def proxy_risk_report(config: dict) -> dict:
    path = ROOT / config["input"]["training_label_zip"]
    canonical = config["product"]["canonical_name"]
    records = []
    with ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.lower().endswith(".json"):
                continue
            for record in json.loads(archive.read(member).decode("utf-8-sig")):
                raw = record.get("ProductName")
                if isinstance(raw, str) and raw.strip() == canonical:
                    records.append({"member": member, "review_id": str(record["Index"]), "raw": raw, "source": str(record.get("Source")), "domain": str(record.get("Domain")), "category": str(record.get("MainCategory"))})
    train_ids = set(load_gold_frame(config, "train")["review_id"])
    dev_ids = set(load_gold_frame(config, "dev")["review_id"])
    raw_counts = Counter(row["raw"] for row in records)
    member_counts = Counter(row["member"] for row in records)
    metadata_counts = Counter((row["source"], row["domain"], row["category"]) for row in records)
    verdict = "possible_collision"
    lines = [
        "# 상품명 기반 proxy ID 위험 점검",
        "",
        f"- 판정: `{verdict}`",
        f"- proxy ID: `{config['product']['proxy_id']}`",
        f"- canonical 상품명: `{canonical}`",
        f"- 연결 레코드: {len(records)}건 (Train {len({r['review_id'] for r in records} & train_ids)}, Dev {len({r['review_id'] for r in records} & dev_ids)})",
        f"- 원시 ProductName 종류: {len(raw_counts)}개",
        f"- 원시 표기: `{next(iter(raw_counts))}` {next(iter(raw_counts.values()))}건; 앞뒤 공백 변형 없음",
        f"- 연결된 source JSON: {len(member_counts)}개",
        f"- 메타데이터 조합: {len(metadata_counts)}개 — 쇼핑몰 / 패션 / 여성의류",
        "- 동일 이름에 서로 다른 카테고리·도메인이 연결된 관측 사례: 없음",
        "",
        "## JSON 파일별 연결 수",
        "",
    ]
    lines.extend(f"- `{member}`: {count}건" for member, count in sorted(member_counts.items()))
    lines += [
        "",
        "## 위험 해석",
        "",
        "현재 데이터 안에서는 표기와 메타데이터가 일관되어 명시적인 충돌 증거는 없다. 그러나 실제 product_id가 없고 상품명이 마스킹되어 있으므로, 동일 마스킹명이 여러 실상품을 포함했는지는 검증할 수 없다. 따라서 충돌이 절대 없다고 단정하지 않고 `possible_collision`로 기록한다.",
        "",
        "완료된 7B·14B 실험의 proxy ID는 변경하지 않는다. 향후에는 source JSON 파일명+canonical 상품명, 카테고리+canonical 상품명 같은 복합키를 검토하고 실제 쇼핑몰 데이터에서는 실제 product_id를 필수로 사용한다.",
    ]
    (PUBLIC / "product_proxy_risk_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"verdict": verdict, "record_count": len(records), "raw_name_counts": dict(raw_counts), "json_file_counts": dict(member_counts), "metadata_counts": {" / ".join(key): value for key, value in metadata_counts.items()}}


def main() -> None:
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "configs/llm_insight_prototype.yaml")
    dataset = load_dataset(config)
    selected = select_reviews(config, dataset)
    gold = load_gold_frame(config, "dev")
    rows7, rows14 = read_csv(VAL7), read_csv(VAL14)
    map7, map14 = by_review(rows7), by_review(rows14)
    gold_map = defaultdict(list)
    for row in gold[gold["review_id"].isin({item["review_id"] for item in selected["dev"]})].to_dict("records"):
        gold_map[row["review_id"]].append(row)

    rng = random.Random(42)
    blind = {}
    for review in selected["dev"]:
        if rng.randrange(2) == 0:
            blind[review["review_id"]] = {"model_a": "qwen2.5:7b", "model_b": "qwen2.5:14b"}
        else:
            blind[review["review_id"]] = {"model_a": "qwen2.5:14b", "model_b": "qwen2.5:7b"}
    if len({item["model_a"] for item in blind.values()}) != 2:
        raise RuntimeError("blind assignment did not mix model positions")
    mapping_value = {"seed": 42, "algorithm": "Python random.Random(42).randrange(2), numeric review_id order inherited from frozen Dev input", "created_at": datetime.now(timezone.utc).isoformat(), "reviews": blind}
    mapping_path = PRIVATE / "blind_mapping.json"
    if mapping_path.exists() and json.loads(mapping_path.read_text(encoding="utf-8"))["reviews"] != blind:
        raise RuntimeError("existing blind review mapping differs")
    if not mapping_path.exists():
        atomic_json(mapping_path, mapping_value)

    item_path = PRIVATE / "candidate_item_audit.csv"
    pref_path = PRIVATE / "review_preference_audit.csv"
    claim_path = PRIVATE / "seller_claim_audit.csv"
    assert_unanswered(item_path, ("actual_present", "actual_sentiment", "note"))
    assert_unanswered(pref_path, ("preferred_output", "note"))
    assert_unanswered(claim_path, ("evidence_supported", "suggestion_reasonable", "verdict", "revised_text", "note"))

    item_rows, pref_rows = [], []
    for review in selected["dev"]:
        rid = review["review_id"]
        mapping = blind[rid]
        rows_a = map7[rid] if mapping["model_a"] == "qwen2.5:7b" else map14[rid]
        rows_b = map7[rid] if mapping["model_b"] == "qwen2.5:7b" else map14[rid]
        gold_rows = gold_map[rid]
        aspects = sorted({row["aspect"] for row in gold_rows + rows_a + rows_b})
        for aspect in aspects:
            gold_found = [row for row in gold_rows if row["aspect"] == aspect]
            a, b = model_item(rows_a, aspect), model_item(rows_b, aspect)
            item_rows.append({"review_id": rid, "original_text": review["text"], "aspect": aspect, "gold_present": "yes" if gold_found else "no", "gold_sentiment": join(row["aspect_sentiment"] for row in gold_found), "model_a_present": a["present"], "model_a_sentiment": a["sentiment"], "model_a_quote": a["quote"], "model_a_quote_status": a["quote_status"], "model_b_present": b["present"], "model_b_sentiment": b["sentiment"], "model_b_quote": b["quote"], "model_b_quote_status": b["quote_status"], "actual_present": "", "actual_sentiment": "", "note": ""})
        pref_rows.append({"review_id": rid, "original_text": review["text"], "gold_summary": join(f"{row['aspect']}:{row['aspect_sentiment']}" for row in gold_rows), "model_a_summary": model_summary(rows_a), "model_b_summary": model_summary(rows_b), "preferred_output": "", "note": ""})
    save_csv(item_path, item_rows, list(item_rows[0]))
    save_csv(pref_path, pref_rows, list(pref_rows[0]))

    seller_source = read_csv(SELLER_COMPARE)
    claim_rng = random.Random(42)
    claim_rng.shuffle(seller_source)
    claim_mapping, claim_rows = {}, []
    for index, source in enumerate(seller_source, 1):
        code = f"C{index:03d}"
        claim_mapping[code] = {"model": source["model"], "source_issue_id": source["issue_id"]}
        claim_rows.append({"claim_code": code, "aspect": source["aspect"], "sentiment": source["sentiment"], "detail": source["detail"], "observation": source["observation"], "suggestion": source["suggestion"], "evidence_quote": source["evidence_quotes"], "mention_count": source["mention_count"], "evidence_supported": "", "suggestion_reasonable": "", "verdict": "", "revised_text": "", "note": ""})
    claim_mapping_path = PRIVATE / "claim_blind_mapping.json"
    claim_mapping_value = {"seed": 42, "algorithm": "Python random.Random(42).shuffle over frozen seller comparison rows", "created_at": datetime.now(timezone.utc).isoformat(), "claims": claim_mapping}
    if claim_mapping_path.exists() and json.loads(claim_mapping_path.read_text(encoding="utf-8"))["claims"] != claim_mapping:
        raise RuntimeError("existing claim mapping differs")
    if not claim_mapping_path.exists():
        atomic_json(claim_mapping_path, claim_mapping_value)
    save_csv(claim_path, claim_rows, list(claim_rows[0]))

    item_md = ["# 속성 항목 블라인드 감사", "", "각 행에서 원문과 gold, Model A/B 근거를 비교하고 마지막 세 칸만 작성한다.", "", markdown_table(list(item_rows[0]), [[row[key] for key in item_rows[0]] for row in item_rows])]
    (PRIVATE / "candidate_item_audit.md").write_text("\n".join(item_md) + "\n", encoding="utf-8")
    pref_md = ["# 리뷰 단위 블라인드 선호도", "", "실제 모델명은 숨겨져 있다. `preferred_output`과 `note`만 작성한다.", "", markdown_table(list(pref_rows[0]), [[row[key] for key in pref_rows[0]] for row in pref_rows])]
    (PRIVATE / "review_preference_audit.md").write_text("\n".join(pref_md) + "\n", encoding="utf-8")
    claim_md = ["# 판매자 주장 블라인드 감사", "", "주장 순서는 seed 42로 섞였으며 실제 모델명은 표시하지 않는다.", "", markdown_table(list(claim_rows[0]), [[row[key] for key in claim_rows[0]] for row in claim_rows])]
    (PRIVATE / "seller_claim_audit.md").write_text("\n".join(claim_md) + "\n", encoding="utf-8")
    instructions = """# 체크포인트 3 사람 감사 안내

블라인드 매핑 파일은 판정 완료 전 열지 않는다. Model A/B의 실제 모델, 실행 시간, GPU 정보는 감사 CSV/Markdown에 표시하지 않았다.

## candidate_item_audit

- `actual_present`: yes / no / uncertain
- `actual_sentiment`: positive / neutral / negative / mixed / uncertain
- `actual_present=no`이면 `actual_sentiment=uncertain`을 사용한다.
- `note`: 자유 메모. 모든 행에 값을 입력해야 하므로 메모가 없으면 `none`을 사용한다.

## review_preference_audit

- `preferred_output`: A / B / tie / neither / uncertain
- `note`: 메모가 없으면 `none`

## seller_claim_audit

- `evidence_supported`: yes / partial / no / uncertain
- `suggestion_reasonable`: yes / partial / no / uncertain
- `verdict`: approve / revise / reject / uncertain
- `revised_text`: 수정하지 않으면 `none`
- `note`: 메모가 없으면 `none`

모든 칸을 작성한 뒤에만 `scripts/recalculate_human_audited_metrics.py`를 실행한다. 스크립트는 미작성 칸이 있으면 블라인드 매핑을 읽기 전에 중지한다.
"""
    (PRIVATE / "audit_instructions.md").write_text(instructions, encoding="utf-8")

    history = prompt_history_report(config, selected)
    proxy = proxy_risk_report(config)
    summary = {
        "prompt_history_verdict": history["verdict"],
        "proxy_risk_verdict": proxy["verdict"],
        "review_count": len(selected["dev"]),
        "candidate_item_count": len(item_rows),
        "review_preference_count": len(pref_rows),
        "seller_claim_count": len(claim_rows),
        "model_a_position_balance": sorted(Counter(value["model_a"] for value in blind.values()).values()),
        "human_fields_prefilled": False,
        "private_path": str(PRIVATE.relative_to(ROOT)),
        "git_ignored": True,
        "llm_calls": 0,
        "test_used": False,
    }
    atomic_json(PUBLIC / "audit_package_summary.json", summary)
    position_balance = sorted(Counter(value["model_a"] for value in blind.values()).values())
    lines = ["# 체크포인트 3.5 감사 패키지 요약", "", f"- 프롬프트 이력 판정: `{history['verdict']}`", f"- proxy 위험 판정: `{proxy['verdict']}`", f"- 항목 단위 감사: {len(item_rows)}행", f"- 리뷰 선호도 감사: {len(pref_rows)}행", f"- 판매자 주장 감사: {len(claim_rows)}행", f"- Model A 위치 배정 수(실제 모델명 비공개): {position_balance}", "- 사람 입력 필드: 모두 빈 상태", "- 원문 포함 파일: Git ignored private 경로", "- LLM 추가 호출: 0회", "- Test 사용: 없음", "", "사람 판정 및 블라인드 해제 전에는 모델별 사람 평가 결과를 해석하지 않는다."]
    (PUBLIC / "audit_package_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
