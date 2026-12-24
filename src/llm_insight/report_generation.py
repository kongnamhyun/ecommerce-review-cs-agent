"""Generate and audit seller observations from validated aggregates only."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .extraction import atomic_json
from .prompts import seller_messages
from .schemas import SELLER_SCHEMA, strict_json_loads, validate_seller

UNSUPPORTED = re.compile(r"반품률|불량률|매출|모든 고객|제품은? 불량|결함")
NUMBER = re.compile(r"(?<![A-Za-z가-힣])\d+(?:\.\d+)?%?")


def seller_input(aggregated: dict) -> list[dict]:
    candidates = sorted(aggregated["aspects"], key=lambda row: (-row["sentiment_review_counts"]["negative"], -row["mention_count"], row["aspect"]))
    rows = []
    for index, row in enumerate(candidates[:5], 1):
        if not row["finding_ids"]:
            continue
        rows.append({"issue_id": f"I{index:03d}", "aspect": row["aspect"], "sentiment_review_counts": row["sentiment_review_counts"], "details": row["details"], "mention_count": row["mention_count"], "review_ids": row["review_ids"], "ratio": row["ratio"], "representative_quotes": row["representative_quotes"], "source_finding_ids": row["finding_ids"]})
    return rows


def generate_seller_report(client, config: dict, aggregated: dict, private_root: Path) -> dict:
    product_id = config["product"]["proxy_id"]
    inputs = seller_input(aggregated)
    event = client.chat("seller_report", seller_messages(product_id, inputs), SELLER_SCHEMA, "seller_report")
    content = event["response"]["message"]["content"]
    value = validate_seller(strict_json_loads(content), product_id)
    allowed_ids = {finding_id for row in inputs for finding_id in row["source_finding_ids"]}
    audit = []
    accepted = []
    for issue in value["issues"]:
        text = issue["observation"] + " " + issue["suggestion"]
        numeric_check = not bool(NUMBER.search(text))
        unsupported = bool(UNSUPPORTED.search(text))
        source_ok = bool(issue["source_finding_ids"]) and set(issue["source_finding_ids"]) <= allowed_ids
        row = {"product_id": product_id, "issue_id": issue["issue_id"], "observation": issue["observation"], "suggestion": issue["suggestion"], "source_finding_ids": "|".join(issue["source_finding_ids"]), "evidence_quotes": "|".join(quote for item in inputs if item["issue_id"] == issue["issue_id"] for quote in item["representative_quotes"]), "numeric_check": numeric_check, "unsupported_claim": unsupported, "overgeneralization": bool(re.search(r"모든|전체 고객|항상", text)), "human_approved": "pending", "note": "" if source_ok else "unknown source_finding_id"}
        audit.append(row)
        if numeric_check and not unsupported and source_ok:
            accepted.append(issue)
    result = {"product_id": product_id, "total_review_count": aggregated["total_review_count"], "processed_review_count": aggregated["processed_review_count"], "issues": accepted, "all_generated_issues": value["issues"], "claim_audit": audit, "actual_prompt_tokens": event["response"].get("prompt_eval_count"), "actual_output_tokens": event["response"].get("eval_count"), "seconds": event["seconds"]}
    atomic_json(private_root / "seller_reports" / "seller_report.json", result)
    private_root.joinpath("seller_reports").mkdir(parents=True, exist_ok=True)
    with (private_root / "seller_reports" / "claim_audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]) if audit else ["product_id", "issue_id", "observation", "suggestion", "source_finding_ids", "evidence_quotes", "numeric_check", "unsupported_claim", "overgeneralization", "human_approved", "note"])
        writer.writeheader(); writer.writerows(audit)
    lines = ["# 판매자용 리뷰 인사이트", "", f"- 전체 리뷰 수: {aggregated['total_review_count']}", f"- 처리 완료 리뷰 수: {aggregated['processed_review_count']}", "- 사람 검토 상태: pending", ""]
    by_issue = {row["issue_id"]: row for row in inputs}
    for rank, issue in enumerate(accepted, 1):
        source = by_issue.get(issue["issue_id"], {})
        lines += [f"## {rank}. {source.get('aspect', '검증 항목')}", "", f"- 코드 집계 mention_count: {source.get('mention_count', 0)}", f"- 코드 집계 비율: {source.get('ratio', 0):.2%}", f"- 관찰: {issue['observation']}", f"- 제안: {issue['suggestion']}", "- human_approved: pending", ""]
    (private_root / "seller_reports" / "seller_report.md").write_text("\n".join(lines), encoding="utf-8")
    return result
