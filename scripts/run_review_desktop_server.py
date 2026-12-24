"""Receive a CSV over SSH and run the existing school-server analyzer."""

from hashlib import sha256
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import run_product_report as runner

LIMIT = 32 * 1024 * 1024


def reply(**payload):
    print(json.dumps(payload, ensure_ascii=True))
    return 1 if "error" in payload else 0


def main():
    os.umask(0o077)
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return reply(error="key_missing")
    data = sys.stdin.buffer.read(LIMIT + 1)
    if not data or len(data) > LIMIT:
        return reply(error="source_limit")
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        product = next(reader)["product_id"]
    except (UnicodeError, csv.Error, KeyError, StopIteration):
        return reply(error="invalid_csv")
    jobs = runner.ROOT / "data/processed/deliverable_reports/desktop_runs"
    jobs.mkdir(parents=True, exist_ok=True, mode=0o700)
    job = Path(mkdtemp(prefix="job-", dir=jobs))
    source = job / "reviews.csv"
    with source.open("xb") as stream:
        stream.write(data)
    try:
        digest, _ = runner.read_input(source, product)
    except (ValueError, TypeError, csv.Error):
        return reply(error="invalid_csv", job=job.name)
    result = job / "result"
    process = subprocess.run([
        sys.executable, "-B", str(runner.ROOT / "scripts/run_product_report.py"),
        "--product-id", product, "--csv", str(source), "--output-dir", str(result), "--live",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if process.returncode:
        return reply(error="analysis_failed", job=job.name)
    report_file = result / "delivery/report.json"
    raw = report_file.read_bytes()
    status = json.loads((result / "analysis/status.json").read_bytes())
    if status.get("status") != "complete" or status.get("report_sha256") != sha256(raw).hexdigest():
        return reply(error="analysis_failed", job=job.name)
    report = json.loads(raw)
    runner.delivery.validate_report(report, runner.delivery.load_contract())
    return reply(csv_sha256=digest, report=report, job=job.name)


if __name__ == "__main__":
    raise SystemExit(main())
