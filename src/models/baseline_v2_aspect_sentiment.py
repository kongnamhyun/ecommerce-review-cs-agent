"""Run gold-aspect input/context and weighting ablations on Dev."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.baseline_v2_common import run

if __name__ == '__main__':
    run('aspect')
