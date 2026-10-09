#!/usr/bin/env python3
"""GPU-only forward/backward/fullgraph/capture qualification for multi-query."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.multiquery import main


if __name__ == "__main__":
    raise SystemExit(main(qualification=True))
