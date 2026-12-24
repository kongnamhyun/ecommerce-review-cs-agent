"""Replay saved extraction and pipeline metrics and emit public reports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import DERIVED, PRIVATE, PUBLIC, ROOT, extraction_metrics, pipeline_metrics, read_jsonl, sha256_file, write_json
from .predict import load_journal
from .train import gold_by_review


def manifest_current(relative_paths):
    result = {}
    for relative in relative_paths:
        path = ROOT / relative
        if not path.exists():
            result[relative] = None
        else:
            stat = path.stat()
            result[relative] = [stat.st_size, stat.st_mtime_ns, sha256_file(path)]
    return result


def main():
    config = json.loads((PUBLIC / "experiment_config.json").read_text())
    audit = json.loads((PUBLIC / "data_audit.json").read_text())
    final = json.loads((PUBLIC / "final_metrics.json").read_text())
    extraction_saved = json.loads((PUBLIC / "dev_extraction_metrics.json").read_text())
    pipeline_saved = json.loads((PUBLIC / "pipeline_metrics.json").read_text())
    reviews = read_jsonl(DERIVED / "dev.jsonl")
    gold = gold_by_review(reviews)
    checkpoint_hash = sha256_file(PRIVATE / "best.pt")
    events = load_journal(PRIVATE / "dev_predictions.jsonl", config["fingerprint"], checkpoint_hash)
    if len(events) != len(reviews) or set(events) != set(gold):
        raise AssertionError("Dev prediction row alignment")
    predictions = {review_id: event["predictions"] for review_id, event in events.items()}
    texts = {r["review_id"]: r["review_text"] for r in reviews}
    for rid, items in predictions.items():
        keys = [(p["aspect"], p["start"], p["end"]) for p in items]
        assert len(keys) == len(set(keys)), "Duplicate decoded tuple"
        for p in items:
            assert 0 <= p["start"] < p["end"] <= len(texts[rid])
            assert texts[rid][p["start"]:p["end"]] == p["evidence"]
    assert checkpoint_hash == final["checkpoint_sha256"]
    unsigned = {k: v for k, v in config.items() if k != "fingerprint"}
    from .common import canonical
    assert hashlib.sha256(canonical(unsigned).encode()).hexdigest() == config["fingerprint"]
    for split in ("train", "dev"):
        assert sha256_file(DERIVED / f"{split}.jsonl") == config["data_hashes"][f"derived_{split}"]
    extraction = extraction_metrics(gold, predictions)
    if extraction != extraction_saved["metrics"] or extraction != final["metrics"]:
        raise AssertionError("Extraction metric replay mismatch")
    pipeline_replayed = {}
    for condition in ("unweighted", "mild"):
        rows = read_jsonl(PRIVATE / f"pipeline_predictions_{condition}.jsonl")
        if len(rows) != len(reviews) or len({row["review_id"] for row in rows}) != len(reviews):
            raise AssertionError("Pipeline prediction alignment")
        predicted = {row["review_id"]: row["predictions"] for row in rows}
        assert set(predicted) == set(gold)
        measured = pipeline_metrics(gold, predicted)
        if measured != pipeline_saved["conditions"][condition]["metrics"]:
            raise AssertionError("Pipeline metric replay mismatch")
        pipeline_replayed[condition] = measured
    before = json.loads((PRIVATE / "preservation_before.json").read_text())
    current = manifest_current(before.keys())
    changed = [path for path in before if before[path] != current[path]]
    # The original manifest included the eight unfinished files of this task.
    # Keep that baseline intact and disclose every authorized task-code delta.
    authorized = {path: {"before": before[path], "after": current[path]} for path in changed
                  if path.startswith("src/models/aspect_extraction/")}
    protected_changed = [path for path in changed if path not in authorized]
    if protected_changed:
        raise AssertionError(f"Protected pre-existing files changed: {protected_changed[:5]}")
    public_text = "\n".join(path.read_text(encoding="utf-8") for path in PUBLIC.glob("*.md"))
    raw_leaks = sum(review["review_text"] in public_text for review in reviews if review["review_text"])
    if raw_leaks:
        raise AssertionError("Raw Dev review leaked to public Markdown")
    verification = {
        "status": "complete_verified",
        "config_fingerprint": config["fingerprint"],
        "train_usable_reviews": audit["splits"]["train"]["usable_reviews"],
        "dev_usable_reviews": audit["splits"]["dev"]["usable_reviews"],
        "dev_prediction_reviews": len(events),
        "duplicate_prediction_reviews": 0,
        "missing_prediction_reviews": 0,
        "extraction_metrics_recalculated": True,
        "pipeline_metrics_recalculated": True,
        "best_checkpoint_reload_identical": final["reload_identical"],
        "best_checkpoint_sha256": checkpoint_hash,
        "protected_existing_files": len(before),
        "protected_existing_files_changed": protected_changed,
        "authorized_unfinished_task_source_changes": authorized,
        "original_manifest_sha256": sha256_file(PRIVATE / "preservation_before.json"),
        "unrelated_protected_files": sum(not p.startswith("src/models/aspect_extraction/") for p in before),
        "public_raw_review_leaks": raw_leaks,
        "test_accessed_or_evaluated": False,
    }
    write_json(PUBLIC / "verification.json", verification)

    exact = extraction["exact_micro"]
    relaxed = extraction["relaxed_iou_0_5_micro"]
    lines = [
        "# KoELECTRA 속성·근거 span 추출 baseline", "",
        "## 데이터 커버리지", "",
        "|split|전체 리뷰|사용 리뷰|전체 주석|사용 주석|리뷰 커버리지|주석 커버리지|", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "dev"):
        item = audit["splits"][split]
        lines.append(f"|{split}|{item['total_reviews']:,}|{item['usable_reviews']:,}|{item['total_annotations']:,}|{item['usable_annotations']:,}|{item['review_coverage']:.2%}|{item['annotation_coverage']:.2%}|")
    lines += [
        "", "위치 미확정 리뷰는 제외했다. 토큰 표현 불가 리뷰는 Train에서만 제외했으며 Dev의 표현 불가 정답은 FN을 포함한 평가 분모에 유지했다. 전체 Dev가 아닌 위치 확정 subset의 조건부 성능이다.", "",
        "## 구조와 설정", "",
        "KoELECTRA base encoder 위에 18개 속성별 biaffine GlobalPointer-style span head를 구현했다. 각 `(aspect, token_start, token_end)`를 직접 점수화하므로 겹치는 구간과 같은 속성의 여러 근거를 보존한다.",
        "유효 token span 전체에 multi-label categorical cross entropy를 적용했다. threshold는 사전 고정한 probability 0.5이며 Dev 탐색을 하지 않았다.",
        f"max_length={config['window']['max_length']}, stride={config['window']['stride']}, max_span_tokens={config['window']['max_span_tokens']}, effective batch={config['training']['effective_batch_size']}, BF16, seed=42, 3 epochs.", "",
        "## 학습 결과", "", "|epoch|Train loss|Dev loss|Exact P|Exact R|Exact F1|Relaxed F1|seconds|", "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for epoch in final["history"]:
        em = epoch["metrics"]["exact_micro"]
        rm = epoch["metrics"]["relaxed_iou_0_5_micro"]
        lines.append(f"|{epoch['epoch']}|{epoch['train_loss']:.6f}|{epoch['dev_loss']:.6f}|{em['precision']:.6f}|{em['recall']:.6f}|{em['f1']:.6f}|{rm['f1']:.6f}|{epoch['seconds']:.1f}|")
    lines += [
        "", f"최고 checkpoint는 epoch {final['best_epoch']}이다. 선택 기준은 `(aspect,start,end)` exact micro F1, 동률이면 낮은 Dev loss, 다시 동률이면 이른 epoch이다.",
        f"학습 실행 시간 {final['training_seconds_this_run']:.1f}초, peak allocated {final['peak_allocated_bytes']/1024**3:.3f} GiB. GPU UUID `{final['gpu_start']['physical_gpu_uuid']}`.", "",
        "## Dev 추출 평가", "",
        "|평가|Precision|Recall|F1|TP|FP|FN|", "|---|---:|---:|---:|---:|---:|---:|",
        f"|속성+구간 exact|{exact['precision']:.6f}|{exact['recall']:.6f}|{exact['f1']:.6f}|{exact['tp']}|{exact['fp']}|{exact['fn']}|",
        f"|속성+구간 IoU≥0.5|{relaxed['precision']:.6f}|{relaxed['recall']:.6f}|{relaxed['f1']:.6f}|{relaxed['tp']}|{relaxed['fp']}|{relaxed['fn']}|",
        f"|구간 exact, 속성 무시|{extraction['span_only_exact_micro']['precision']:.6f}|{extraction['span_only_exact_micro']['recall']:.6f}|{extraction['span_only_exact_micro']['f1']:.6f}|{extraction['span_only_exact_micro']['tp']}|{extraction['span_only_exact_micro']['fp']}|{extraction['span_only_exact_micro']['fn']}|",
        f"|리뷰별 속성 존재 micro|{extraction['aspect_presence_micro']['precision']:.6f}|{extraction['aspect_presence_micro']['recall']:.6f}|{extraction['aspect_presence_micro']['f1']:.6f}|{extraction['aspect_presence_micro']['tp']}|{extraction['aspect_presence_micro']['fp']}|{extraction['aspect_presence_micro']['fn']}|",
        "", f"고정 18개 속성 Macro F1은 {extraction['exact_macro_f1_fixed_18']:.6f}이다. 각 속성 exact F1을 support와 무관하게 평균하고 zero-support/zero-prediction은 0으로 계산한다.", "",
        "## 감성분류 연결", "", "|조건|Pipeline exact Precision|Recall|F1|TP|FP|FN|", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in ("unweighted", "mild"):
        item = pipeline_replayed[condition]["exact_micro"]
        lines.append(f"|{condition}|{item['precision']:.6f}|{item['recall']:.6f}|{item['f1']:.6f}|{item['tp']}|{item['fp']}|{item['fn']}|")
    lines += [
        "", "## 속성별 exact 지표", "", "|속성|Precision|Recall|F1|support|", "|---|---:|---:|---:|---:|",
    ]
    for aspect, item in extraction["per_aspect"].items():
        lines.append(f"|{aspect}|{item['precision']:.6f}|{item['recall']:.6f}|{item['f1']:.6f}|{item['tp'] + item['fn']}|")
    lines += [
        "", "Pipeline 평가는 추출 예측만 감성분류기에 전달했다. 추출 누락은 FN, 오탐은 FP에 포함했으며 gold 속성·근거를 추론 입력에 사용하지 않았다. Unweighted와 Mild를 모두 보고하고 최종 채택은 확정하지 않았다.", "",
        "## 한계", "",
        "- 위치 확정 subset 성능이다. 제외 리뷰를 음성 사례로 사용하지 않았으며 전체 Dev strict span 성능으로 해석할 수 없다.",
        "- 원본에는 공식 start/end가 없어 문자열과 공백 정규화 역매핑으로 좌표를 구축했다.",
        "- score는 sigmoid 변환한 모델 점수이며 보정된 확률이 아니다.",
        "- Test에는 접근하거나 평가하지 않았다.",
    ]
    (PUBLIC / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
