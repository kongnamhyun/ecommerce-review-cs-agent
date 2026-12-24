#!/usr/bin/env python3
"""Run the approved LLM insight prototype through checkpoint 2 only."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_insight.runner import dev, prepare, run_all, smoke

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["prepare", "smoke", "dev", "all"])
args = parser.parse_args()
result = {"prepare": prepare, "smoke": smoke, "dev": dev, "all": run_all}[args.command]()
if args.command == "prepare":
    manifest = result["manifest"]
    printable = {
        "status": "prepare_complete",
        "train_smoke_review_ids": manifest["train_smoke_review_ids"],
        "dev_review_count": len(manifest["dev_review_ids"]),
        "train_dev_overlap": manifest["train_dev_overlap"],
        "actual_input_files": manifest["actual_input_files"],
    }
elif args.command == "all":
    printable = result
else:
    printable = {"status": args.command + "_complete"}
print(json.dumps(printable, ensure_ascii=False, default=str))
