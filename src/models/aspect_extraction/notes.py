"""Aggregate final interpretation and reproducibility metadata (no raw examples)."""
import json
import subprocess
from collections import Counter
from .common import ROOT, PUBLIC, PRIVATE, DERIVED, BASE_SNAPSHOT, read_jsonl, sha256_file, write_json

def main():
    load=lambda name: json.loads((PUBLIC/name).read_text())
    audit=load("data_audit.json")
    integrity=load("data_integrity.json")
    final=load("final_metrics.json")
    errors=load("error_analysis.json")
    config=load("experiment_config.json")
    pipeline=load("pipeline_metrics.json")
    reviews=read_jsonl(DERIVED/"dev.jsonl")
    predictions={r["review_id"]:r["predictions"] for r in read_jsonl(PRIVATE/"dev_predictions.jsonl")}
    counts=Counter()
    example_ids=[]
    for r in reviews:
        gold={(a["aspect"],a["start"],a["end"]) for a in r["annotations"]}
        pred={(a["aspect"],a["start"],a["end"]) for a in predictions[r["review_id"]]}
        counts["missed_gold"]+=len(gold-pred)
        counts["false_positive"]+=len(pred-gold)
        counts["reviews_without_predictions"]+=not pred
        for aspect,start,end in pred-gold:
            if (start,end) in {(a[1],a[2]) for a in gold}: counts["wrong_aspect_exact_boundary"]+=1
            elif any(a==aspect and max(s,start)<min(e,end) for a,s,e in gold): counts["same_aspect_overlapping_wrong_boundary"]+=1
            else: counts["other_false_positive"]+=1
        if gold!=pred and len(example_ids)<5: example_ids.append(r["review_id"])
    snapshot_hashes={p.name:sha256_file(p) for p in BASE_SNAPSHOT.iterdir() if p.is_file()}
    source_hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in (ROOT/"src/models/aspect_extraction").glob("*.py")}
    checks=subprocess.run(["git","diff","--check"],cwd=ROOT,capture_output=True,text=True)
    assert checks.returncode==0, checks.stdout+checks.stderr
    details={"config_fingerprint":config["fingerprint"],"actual_snapshot":str(BASE_SNAPSHOT),
        "snapshot_file_hashes":snapshot_hashes,"source_file_hashes":source_hashes,
        "error_counts":dict(counts),"example_error_review_ids":example_ids,
        "git_diff_check":True,"test_accessed":False,
        "resume_test_limitation":"Optimizer/RNG state persisted; no deliberate interruption of this completed GPU run",
        "training_experiment_count":1,"synthetic_tests_passed":13}
    write_json(PUBLIC/"completion_details.json",details)
    lines=["# 재개 작업 및 오류·한계 상세", "",
        "## 경로 및 코드", "",
        "실패 원인은 고정 revision의 `f34b4a` 오타였다. 실제 캐시의 `f34a4b`로 수정했고 다른 revision으로 대체하지 않았다.",
        f"실제 revision: `{config['model_revision']}`. 경로: `{config['backbone_snapshot']}`.",
        "모델과 fast tokenizer 모두 local_files_only로 검증했다. /tmp 초안은 실행 기준이 아니며 모든 재현 코드는 src/models/aspect_extraction에 보존했다.",
        "Test를 포함한 통합 CSV 대신 Training 라벨 ZIP의 RawText와 기존 Train/Dev ID를 연결했다. Test 파일 신규 해시는 계산하지 않았다.",
        "원래 보호 manifest 288개는 교체하지 않았다. 그중 이 작업의 미완성 소스 8개는 수정 대상이며 변경 전후 해시를 verification.json에 공개했다. 나머지 280개 보호 파일은 보존했다.", "",
        "## 데이터 제외와 평가 분모", "",
        "|split|위치 불명 리뷰 제외|토큰 경계 리뷰 제외|사용 리뷰|", "|---|---:|---:|---:|"]
    for split in ("train","dev"):
        s=integrity["splits"][split]; e=s["review_exclusion_reasons"]
        lines.append(f"|{split}|{e.get('unresolved_annotation_location',0)}|{e.get('token_or_window_unrepresentable_annotation',0)}|{s['usable_reviews']}|")
    lines += ["", "Train은 경계 불일치 주석이 있는 리뷰를 통째로 제외해 거짓 음성 학습을 방지했다. 이로 인한 선택 편향과 학습량 감소가 크다.",
        "Dev 1,541리뷰의 5,456주석에는 토큰 경계로 표현 불가한 970주석도 포함된다. 이를 정확 일치로 늘리거나 분모에서 삭제하지 않았다. 원래 Dev 1,550리뷰 전체 성능은 아니다.",
        "원래 전체 Dev 5,494주석에서 경계 불일치는 976개이며, 위치 불명 리뷰 제외 후 970개가 남는다. 두 집계의 분모가 다르다.",
        "정답 주석과 원래 감성·반복 속성·중첩은 파생 파일에 보존했다. 제외 리뷰와 주석은 *_excluded.jsonl, annotation_matches.jsonl, manual_review.jsonl에 남겼다.", "",
        "## 속성별 전체/사용 주석", "", "|속성|Train 전체|Train 사용|Dev 전체|Dev 평가|", "|---|---:|---:|---:|---:|"]
    for a in config["aspects"]:
        tr=audit["splits"]["train"]; dv=audit["splits"]["dev"]
        lines.append(f"|{a}|{tr['aspect_support_all'][a]}|{tr['aspect_support_usable'][a]}|{dv['aspect_support_all'][a]}|{dv['aspect_support_usable'][a]}|")
    lines += ["", "## 반복·중첩·길이별 오류", "", "|그룹|리뷰|Exact P|Exact R|Exact F1|", "|---|---:|---:|---:|---:|"]
    for name,v in errors["groups"].items():
        m=v["exact_micro"]
        if m: lines.append(f"|{name}|{v['reviews']}|{m['precision']:.4f}|{m['recall']:.4f}|{m['f1']:.4f}|")
    lines += ["", f"Dev 문자 길이 사분위 경계: {errors['length_quartile_boundaries']}. 이 구간은 오류 분석용이며 모델 설정을 바꾸는 데 쓰지 않았다.",
        f"오류 집계: `{dict(counts)}`. 공개 예시는 원문 없이 리뷰 ID만 남긴다: {example_ids}.",
        "Exact와 relaxed의 차이는 경계 민감성을 보여주지만, 이것만으로 모든 오류 원인을 확정할 수는 없다.", "",
        "## 구현 및 측정 방식", "",
        "18개 속성별 시작/끝 선형 투영에 RoPE를 적용한 bilinear(GlobalPointer-style) span 점수다. 독립 BIO 태그 또는 별도 시작/끝 분류가 아니다. 원래 biaffine 초안의 구조를 유지했다.",
        "Loss는 속성별 valid span 전체의 logsumexp 음성항과 양성항 합이다. 특수토큰·padding·역방향·길이 초과 span은 마스킹했다. threshold logit=0은 고정이며 sigmoid score는 보정 확률이 아니다.",
        "max_length=128은 Train token p99=126으로 선택했고 최대 span=33, overlap stride=32는 Train 확정 경계 통계에서 고정했다. 동일 (aspect,start,end) window 중복만 max score로 합쳤다.",
        "Dev loss는 표현 가능한 token targets 기준 진단값이며, 주 지표 exact/relaxed는 표현 불가 gold까지 포함한다. 선택 기준은 exact F1, 동률은 낮은 Dev loss와 이른 epoch다.",
        "Relaxed TP는 같은 속성에서 IoU≥0.5를 간선으로 한 최대 일대일 매칭 수다. span-only 지표는 속성만 무시한 주석 단위 매칭이다. Macro F1은 고정 18개 속성 F1 평균(0 분모는 0)이다.",
        "추론에 gold를 전달하지 않았다. 두 기존 seed42 감성 checkpoint에 예측 속성/근거 pair만 입력했고 각각의 weights hash를 저장했다. 두 후보 모두 유지한다.",
        f"감성 입력 128-token 잘림: Unweighted {pipeline['conditions']['unweighted']['predicted_inputs_truncated_at_128']}, Mild {pipeline['conditions']['mild']['predicted_inputs_truncated_at_128']}.",
        f"GPU UUID: `{final['gpu_start']['physical_gpu_uuid']}`. torch peak allocated={final['peak_allocated_bytes']/1024**3:.3f} GiB, reserved={final['peak_reserved_bytes']/1024**3:.3f} GiB. 이는 프로세스 allocator 측정이며 카드 전체 사용량과 다르다.",
        f"학습+epoch 평가 시간 {final['training_seconds_this_run']:.1f}초(최종 재로딩 검증·별도 예측 시간 제외). 실행 로그는 models/aspect_extraction/*.log에 있다.",
        "100 optimizer step/epoch 종료 checkpoint에 optimizer·scheduler·RNG·shuffle generator·배치 위치를 저장한다. 강제 중단을 통한 GPU 재개 일치 실험은 별도 수행하지 않았다. 비정상 JSONL은 조용히 삭제하지 않고 오류로 중단한다.",
        "단일 seed 첫 baseline이므로 일반화나 최종 채택을 확정하지 않는다. Test, 추가 학습, threshold 탐색, 다운로드·설치·LLM 호출은 수행하지 않았다."]
    (PUBLIC/"resume_and_limitations.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    write_json(PUBLIC/"run_status.json",{"phase":"completed", "config_fingerprint":config["fingerprint"],
        "remaining_training":False,"next_command":".venv/bin/python -B -m src.models.aspect_extraction.verify",
        "checkpoint":"models/aspect_extraction/best.pt","predictions":"models/aspect_extraction/dev_predictions.jsonl"})
    print(json.dumps({"completed":True,"git_diff_check":True,"error_counts":dict(counts)}))

if __name__=="__main__": main()
