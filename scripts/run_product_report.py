"""Run the existing review analysis for a new CSV and export a private delivery folder."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import importlib.util
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import traceback

import export_delivery_report as delivery
import product_report_summary as offline
import product_report_runtime as runtime
import product_report_koelectra as local_ko


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "models/llm_insight_prototype/musinsa_6710476_report_20261118"
CSV_FIELDS = ["product_id", "page", "review_id", "review_text"]


def summary_provenance(*, use_local_ko=False):
    paths = (Path(__file__), Path(offline.__file__), Path(delivery.__file__), Path(runtime.__file__),
             delivery.CONTRACT)
    if use_local_ko:
        paths += (Path(local_ko.__file__),)
    return {"policy_version": offline.POLICY_VERSION,
            "files_sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in paths}}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def read_input(path, product_id):
    if not re.fullmatch(r"[0-9]{1,40}", product_id):
        raise ValueError("상품 번호는 숫자로 입력해 주세요.")
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != CSV_FIELDS:
        raise ValueError("CSV 열은 product_id, page, review_id, review_text 순서여야 합니다.")
    rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV에 유효한 후기 행이 필요합니다.")
    if {row["product_id"] for row in rows} != {product_id}:
        raise ValueError("CSV의 모든 행이 요청한 상품 번호와 일치해야 합니다.")
    ids = [row["review_id"] for row in rows]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[0-9]+", rid) for rid in ids):
        raise ValueError("후기 ID는 중복 없는 숫자여야 합니다.")
    if not all(row["review_text"].strip() for row in rows):
        raise ValueError("본문이 비어 있는 후기가 있습니다.")
    return sha256(raw).hexdigest(), rows


def load_reference(live, local_config=None):
    sys.path.insert(0, str(REFERENCE))
    source = REFERENCE / "run_musinsa_report.py"
    if os.name == "nt" or local_config is not None:
        baseline = runtime.load_portable_reference(source)
    else:
        baseline = load_module("product_analysis_adapter", source)
    config = baseline.load(REFERENCE / "config.json")
    expected = {key: value for key, value in config.items() if key != "fingerprint"}
    baseline.require(baseline.digest(expected) == config["fingerprint"], "REFERENCE_CONFIG_CHANGED")
    baseline.require(baseline.sha(baseline.__file__) == config["runner_sha256"]
                     and baseline.sha(REFERENCE / "musinsa_support.py") == config["support_sha256"],
                     "REFERENCE_ANALYSIS_CHANGED")
    baseline.require(baseline.LABELS == config["label_order"]
                     and baseline.MODEL == config["gemini"]["model"]
                     and baseline.ENDPOINT == config["gemini"]["endpoint"], "REFERENCE_MODEL_CHANGED")
    if local_config is not None:
        config["koelectra"] = runtime.configure_local_checkpoint(
            baseline, config, baseline.load(REFERENCE / "protected_before.json"), ROOT, local_config,
        )
    elif live:
        baseline.require(sys.prefix == config["python_prefix"]
                         and all(metadata.version(k) == v for k, v in config["packages"].items()),
                         "REFERENCE_ENVIRONMENT_CHANGED")
        checkpoint = Path(config["koelectra"]["overall"])
        assets = [baseline.PREVIOUS / "ko_adapter.py", baseline.QUOTA]
        assets.extend(checkpoint / name for name in runtime.MODEL_FILES)
        protected = baseline.load(REFERENCE / "protected_before.json")
        baseline.require(all(baseline.sha(path) == protected[str(path)]["sha256"] for path in assets),
                         "REFERENCE_WEIGHTS_OR_ADAPTER_CHANGED")
    return baseline, config


def redact_rows(baseline, csv_rows):
    output = []
    for row in csv_rows:
        text, counts, spans = baseline.support.redact(row["review_text"])
        baseline.require(text.strip() and not baseline.support.residual_pii(text), "REDACTION_FAILED")
        output.append({
            "review_id": row["review_id"], "model_text": text,
            "source_text_sha256": baseline.text_hash(row["review_text"]),
            "model_text_sha256": baseline.text_hash(text),
            "redaction_counts": counts, "redaction_spans_without_original_values": spans,
        })
    return output


def verified_fixture(path, product_id, csv_hash, rows, baseline):
    fixture = json.loads(path.read_bytes())
    baseline.require(set(fixture) == {"product_id", "csv_sha256", "reviews"}
                     and fixture["product_id"] == product_id and fixture["csv_sha256"] == csv_hash,
                     "MOCK_INPUT_IDENTITY_MISMATCH")
    replies = fixture["reviews"]
    baseline.require(set(replies) == {row["review_id"] for row in rows}, "MOCK_REVIEW_COVERAGE")
    for reply in replies.values():
        baseline.require(set(reply) == {"overall_sentiment", "gemini_response"}
                         and reply["overall_sentiment"] in baseline.LABELS
                         and isinstance(reply["gemini_response"], dict), "MOCK_RESPONSE_SCHEMA")
    return replies


class MockClient:
    """Return a saved model envelope through the real extraction job validator."""

    def __init__(self, baseline, replies):
        self.baseline = baseline
        self.replies = replies

    def call(self, review_id, attempt_id, payload):
        raw = self.replies[review_id]["gemini_response"]
        self.baseline.save(f"raw/{attempt_id}.json", raw, True)
        return raw, 0, None


def mock_overall(baseline, config, rows, replies):
    for row in rows:
        rid = row["review_id"]
        sentiment = replies[rid]["overall_sentiment"]
        baseline.save(f"predictions/koelectra/{rid}.json", {
            "identity": {"fingerprint": config["fingerprint"], "review_id": rid,
                         "model_text_sha256": row["model_text_sha256"]},
            "status": "success", "sentiment": sentiment,
            "metadata": {"truncated": False, "source": "mock_response",
                         "probabilities": [float(label == sentiment) for label in baseline.LABELS]},
        }, True)


def analyze(baseline, config, rows, replies, wait, extractor_factory=runtime.GeminiAspectExtractor):
    client = None
    if replies is None:
        baseline.ko_run(config, rows)
    else:
        mock_overall(baseline, config, rows, replies)
        client = MockClient(baseline, replies)

    extractor = extractor_factory(baseline, config, wait=wait, client=client)
    for row in rows:
        extractor.extract(row)
    aggregate = extractor.aggregate(rows)
    baseline.require(aggregate["overall"]["successful_reviews"] == aggregate["Gemini_successful_reviews"]
                     == len(rows), "INCOMPLETE_ANALYSIS")
    return aggregate


def build_public_report(product_id, rows, aggregate, is_mock, *, sample_pages=(), har_coverage=None):
    cards = offline.build_summary(rows, aggregate)
    summary = {section: [{"points": [
        {field: point[field] for field in ("text", "sentiment", "unique_review_count")}
        for point in item["points"]
    ]} for item in items] for section, items in cards.items()}
    public = {
        "schema_version": delivery.BUYER_REPORT_VERSION,
        "product_id": product_id,
        "display_name": "가상 상품 (모의 응답)" if is_mock else f"무신사 상품 {product_id}",
        "review_count": len(rows),
        "human_reviewed": False,
        "summary_status": "ready" if any(summary.values()) else "empty",
        "summary": summary,
        "sample_pages": list(sample_pages),
        "overall_counts": aggregate["overall"]["counts"],
        "aspects": [{"aspect": row["aspect"], "mention_count": row["mentioned_reviews"],
                     "counts": {sentiment: row[sentiment] for sentiment in offline.LABELS}}
                    for row in aggregate["aspect_counts"]],
    }
    if har_coverage is not None:
        public[delivery.HAR_COVERAGE] = har_coverage
    public["model_reactions"] = offline.build_model_reactions(summary, public["aspects"])
    return delivery.validate_report(public, delivery.load_contract()), cards, offline.METHOD


def observed_sample_pages(csv_rows):
    pages = {row["page"] for row in csv_rows}
    if not all(re.fullmatch(r"(?:0|[1-9][0-9]{0,8})", page) for page in pages):
        return []
    return sorted(map(int, pages))


def publish_delivery(output, public, baseline):
    contract = delivery.load_contract()
    report = delivery.validate_report(public, contract)
    html = delivery.render_html(report, contract, ai_caption=True)
    target = output / "delivery"
    baseline.require(not target.exists(), "DELIVERY_ALREADY_EXISTS")
    report_json = baseline.canon(public) + "\n"
    if os.name == "nt":
        # Each run owns a fresh output directory. The Windows UI waits for
        # successful worker exit, and replay requires a complete status/hash.
        # Avoid renaming a populated directory on Windows (WinError 5).
        target.mkdir(mode=0o700)
        try:
            for filename, contents in (("report.html", html), ("report.json", report_json)):
                with (target / filename).open("x", encoding="utf-8") as stream:
                    stream.write(contents)
        except BaseException:
            shutil.rmtree(target, ignore_errors=True)
            raise
        return target
    # Both files stay hidden until rendered and validated.
    with TemporaryDirectory(prefix=".delivery-", dir=output) as name:
        staging = Path(name)
        (staging / "report.html").write_text(html, encoding="utf-8")
        (staging / "report.json").write_text(report_json, encoding="utf-8")
        staging.rename(target)
    return target


def replay_saved(args, csv_hash, csv_rows):
    baseline, reference = load_reference(live=False)
    source = args.saved_analysis.resolve(strict=True)
    legacy = args.saved_manifest is not None
    baseline.OUT = source if legacy else source / "analysis"
    baseline.NETWORK = False
    sys.addaudithook(baseline.guard)
    config = baseline.load(baseline.OUT / "config.json")
    fingerprint = {key: value for key, value in config.items() if key != "fingerprint"}
    baseline.require(config["fingerprint"] == baseline.digest(fingerprint), "SAVED_CONFIG_MISMATCH")
    if legacy:
        # The archived single-product run predates analysis/ and status.json.
        # Its completed public export has an existing CSV-and-report binding.
        baseline.require(config["version"] == "musinsa-single-product-report-v1" and config == reference,
                         "SAVED_CONFIG_MISMATCH")
        mode = "live"
        binding = delivery.load_binding(args.saved_manifest)
        original, _ = delivery.read_verified_report(args.csv, binding, delivery.load_contract())
        original_hash = binding["public_report_sha256"]
    else:
        baseline.require(config["version"] == "product-csv-report-v1"
                         and config["reference_fingerprint"] == reference["fingerprint"]
                         and config["mode"] in {"live", "mock", "offline"}, "SAVED_CONFIG_MISMATCH")
        mode = config["mode"]
        baseline.require(config["review_count"] == len(csv_rows), "SAVED_CSV_MISMATCH")
        status = baseline.load(baseline.OUT / "status.json")
        original_path = source / "delivery/report.json"
        original_hash = status["report_sha256"]
        baseline.require(status["status"] == "complete" and original_hash == baseline.sha(original_path),
                         "SAVED_REPORT_NOT_COMPLETE")
        original = delivery.validate_report(baseline.load(original_path), delivery.load_contract())
    baseline.require(config["product_id"] == args.product_id and config["source_csv_sha256"] == csv_hash,
                     "SAVED_CSV_MISMATCH")
    inputs = baseline.OUT / "inputs/redacted_reviews.json"
    rows = baseline.load(inputs)
    baseline.require(baseline.sha(inputs) == config["inputs_sha256"] and rows == redact_rows(baseline, csv_rows),
                     "SAVED_INPUTS_MISMATCH")
    if mode == "offline":
        aggregate = local_ko.aggregate_saved(baseline, config, rows)
        extracted = aggregate["extraction_successful_reviews"]
    else:
        for row in rows:
            rid = row["review_id"]
            ko = baseline.load(baseline.ko_path(rid))
            gem = baseline.load(baseline.gem_path(rid))
            baseline.require(ko["status"] == gem["status"] == "success"
                             and ko["sentiment"] in baseline.LABELS
                             and gem["model_version"].startswith(baseline.MODEL), "SAVED_PREDICTION_NOT_SUCCESSFUL")
        aggregate = baseline.aggregate(config, rows)
        extracted = aggregate["Gemini_successful_reviews"]
    baseline.require(aggregate["overall"]["successful_reviews"] == extracted == len(rows), "INCOMPLETE_ANALYSIS")
    public, cards, method = build_public_report(args.product_id, rows, aggregate, mode == "mock",
                                               sample_pages=observed_sample_pages(csv_rows),
                                               har_coverage=original.get(delivery.HAR_COVERAGE))
    stable_fields = ("product_id", "review_count", "overall_counts", "aspects")
    baseline.require(all(public[key] == original[key] for key in stable_fields), "SAVED_REPORT_AGGREGATE_MISMATCH")
    output = args.output_dir.resolve()
    baseline.require(not output.is_relative_to(source), "OUTPUT_INSIDE_SAVED_RUN")
    output.mkdir(parents=True, exist_ok=False)
    validation = {
        "product_id": args.product_id, "review_count": len(rows), "sample_pages": public["sample_pages"],
        "mode": mode, "method": method, "csv_sha256": csv_hash,
        "summary_provenance": summary_provenance(use_local_ko=mode == "offline"),
        "saved_report_sha256": original_hash, "api_calls": 0,
        "koelectra_saved_successes": aggregate["overall"]["successful_reviews"],
        ("koelectra_extraction_saved_successes" if mode == "offline" else "gemini_saved_successes"): extracted,
        "verified_findings": len(aggregate["verified_findings"]),
        "rejected_findings": len(aggregate["rejected_findings"]),
        "overall_counts": public["overall_counts"], "all_aspect_counts_match_saved_report": True,
        "selected_opinions": {section: [{"aspect": item["aspect"], "topic": item["topic"], "points": [
            {field: point[field] for field in ("text", "sentiment", "unique_review_count")}
            for point in item["points"]
        ]} for item in items] for section, items in cards.items()},
        "model_reactions": public["model_reactions"],
        "delivery_report_sha256": baseline.text_hash(baseline.canon(public) + "\n"),
    }
    with (output / "validation.json").open("x", encoding="utf-8") as handle:
        json.dump(validation, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    target = publish_delivery(output, public, baseline)
    print(str(target))
    return 0


def run(args):
    csv_path = args.csv.resolve(strict=True)
    csv_hash, csv_rows = read_input(csv_path, args.product_id)
    if args.saved_analysis is not None:
        return replay_saved(args, csv_hash, csv_rows)
    mock = args.mock_responses is not None
    use_local_ko = args.offline
    sample_pages = observed_sample_pages(csv_rows)
    har_coverage = None
    if args.har_totals is not None:
        total, pages = args.har_totals
        har_coverage = {"total_reviews": total, "total_pages": pages}
        delivery.validate_har_coverage(har_coverage, len(csv_rows), sample_pages)
    if args.live and not os.environ.get("GEMINI_API_KEY", "").strip():
        raise ValueError("Gemini 분석에는 GEMINI_API_KEY가 필요합니다.")
    baseline, ref = load_reference(args.live, args.local_config if args.live else None)
    baseline.NETWORK = args.live
    sys.addaudithook(baseline.guard)
    local_config = local_ko.verified_config(ROOT, args.local_config) if use_local_ko else None
    rows = redact_rows(baseline, csv_rows)
    replies = verified_fixture(args.mock_responses, args.product_id, csv_hash, rows, baseline) if mock else None

    output = args.output_dir.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ValueError("출력 폴더가 이미 있습니다. 새 경로를 지정해 주세요.") from None
    baseline.OUT = output / "analysis"
    baseline.OUT.mkdir(mode=0o700)
    baseline.save("inputs/redacted_reviews.json", rows, True)
    if har_coverage is not None:
        converted = baseline.OUT / "inputs/imported-reviews.csv"
        with csv_path.open("rb") as input_stream, converted.open("xb") as output_stream:
            shutil.copyfileobj(input_stream, output_stream)
        baseline.require(baseline.sha(converted) == csv_hash, "SOURCE_CSV_CHANGED_DURING_IMPORT")
        csv_path = converted
    config = local_config if use_local_ko else {key: ref[key] for key in (
        "koelectra", "label_order", "defs", "gemini", "extract_prompt", "minimum_interval_seconds",
        "timeout_seconds", "maximum_attempts_per_job", "quote_policy", "aggregation",
    )}
    if use_local_ko:
        baseline.require(config["defs"] == ref["defs"] and config["label_order"] == ref["label_order"],
                         "OFFLINE_REPORT_LABEL_DEFINITIONS_MISMATCH")
    config.update({
        "version": "product-csv-report-v1", "product_id": args.product_id,
        "source_csv": str(csv_path), "source_csv_sha256": csv_hash, "review_count": len(rows),
        "mode": "offline" if use_local_ko else "mock" if mock else "live",
        "reference_fingerprint": ref["fingerprint"],
        "inputs_sha256": baseline.sha(baseline.OUT / "inputs/redacted_reviews.json"),
        "summary_provenance": summary_provenance(use_local_ko=use_local_ko),
        "maximum_API_attempts": (0 if use_local_ko else len(rows) + ref["maximum_API_attempts"]
                                 - ref["successful_call_plan"]["review_extraction"]),
    })
    if har_coverage is not None:
        config[delivery.HAR_COVERAGE] = har_coverage
    config["fingerprint"] = baseline.digest(config)
    baseline.save("config.json", config, True)
    baseline.save("status.json", {"status": "running"})

    try:
        if use_local_ko:
            aggregate = local_ko.analyze_product(ROOT, baseline, config, rows)
        else:
            aggregate = analyze(baseline, config, rows, replies, args.wait)
        baseline.require(baseline.sha(csv_path) == csv_hash, "SOURCE_CSV_CHANGED_DURING_ANALYSIS")
        baseline.require(summary_provenance(use_local_ko=use_local_ko) == config["summary_provenance"], "SUMMARY_CODE_CHANGED_DURING_ANALYSIS")
        public, cards, method = build_public_report(args.product_id, rows, aggregate, mock,
                                                   sample_pages=sample_pages, har_coverage=har_coverage)
        baseline.save("validated_summary.json", {"method": method, "mode": config["mode"], "cards": cards,
                    "summary_provenance": config["summary_provenance"],
                    "verified_findings": len(aggregate["verified_findings"]),
                    "rejected_findings": len(aggregate["rejected_findings"])}, True)
        result = publish_delivery(output, public, baseline)
    except Exception as error:
        baseline.save("status.json", {"status": "failed", "error": baseline.safe_error(error)})
        raise
    baseline.save("status.json", {"status": "complete", "report_sha256": baseline.sha(result / "report.json"),
                                  "report_html_sha256": baseline.sha(result / "report.html")})
    print(str(result))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product-id", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--saved-manifest", type=Path, help="이전 단일 상품 실행에 연결된 공개 리포트 매니페스트")
    parser.add_argument("--local-config", type=Path, help="로컬 KoELECTRA CPU 체크포인트 경로 설정")
    parser.add_argument("--har-totals", type=int, nargs=2, metavar=("TOTAL_REVIEWS", "TOTAL_PAGES"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--wait", action="store_true", help="실제 호출에서 분당·일일 한도 대기를 허용")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock-responses", type=Path, help="이 CSV에 연결된 비공개 모의 응답 JSON")
    mode.add_argument("--saved-analysis", type=Path, help="완료된 기존 실행 폴더에서 모델 호출 없이 리포트 재생성")
    mode.add_argument("--live", action="store_true", help="기존 KoELECTRA와 Gemini를 실행")
    mode.add_argument("--offline", action="store_true", help="전체 감성과 속성·근거를 로컬 KoELECTRA로 실행")
    args = parser.parse_args()
    if args.har_totals is not None and not args.offline:
        parser.error("--har-totals는 KoELECTRA 오프라인 분석에서만 사용할 수 있습니다.")
    if args.saved_manifest is not None and args.saved_analysis is None:
        parser.error("--saved-manifest는 --saved-analysis와 함께 사용해 주세요.")
    if args.local_config is not None and not (args.live or args.offline):
        parser.error("--local-config는 --live 또는 --offline과 함께 사용해 주세요.")
    if args.wait and args.offline:
        parser.error("--wait는 Gemini 분석에서만 사용해 주세요.")
    if os.name == "nt" and args.live and args.local_config is None:
        parser.error("Windows 실제 분석에는 --local-config가 필요합니다.")
    if os.name != "nt":
        os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HOME=str(ROOT / "models/transformer/hf_cache"))
    bundle_diagnostic = (args.offline and args.product_id == "90000001" and
                         os.environ.get("REVIEW_BUNDLE_DIAGNOSTICS") == "1")
    try:
        return run(args)
    except ValueError as error:
        if bundle_diagnostic:
            traceback.print_exc()
        # JSONDecodeError messages can include a path position but no document body.
        print(f"리포트 생성 실패. {error}", file=sys.stderr)
    except RuntimeError as error:
        if bundle_diagnostic:
            traceback.print_exc()
        code = str(error) if re.fullmatch("[A-Z0-9_]+", str(error)) else type(error).__name__
        print(f"리포트 생성 실패. {code}", file=sys.stderr)
    except (OSError, KeyError, TypeError, AttributeError) as error:
        if bundle_diagnostic:
            traceback.print_exc()
        print(f"리포트 생성 실패. {type(error).__name__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
