#!/usr/bin/env python3
"""Recalculate only from frozen checkpoint-3.5 v2 human-audit inputs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_insight.human_audit_v2 import main


if __name__ == "__main__":
    main(["recalculate", *sys.argv[1:]])
