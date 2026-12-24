#!/usr/bin/env python3
"""Run checkpoint-3 preflight or the frozen Qwen2.5 14B comparison."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_insight.frozen_model_comparison import prepare, run

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["preflight", "run"])
args = parser.parse_args()
result = prepare(client_required=True)["preflight"] if args.command == "preflight" else run()
print(json.dumps({key: value for key, value in result.items() if key not in {"protected_7b_hashes", "metrics"}}, ensure_ascii=False, default=str))
