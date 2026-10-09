#!/usr/bin/env python3
"""Run candidate semantics, compile contracts, and single-query functional regression.

Historical 2.0.1 release/campaign identity tests intentionally require their
old source bytes.  They remain unchanged and reject this candidate's new
exports.  This is an explicit implementation gate, not a replacement for
the historical full-suite audit or pending CUDA qualification.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    files = [
        "tests/test_api.py", "tests/test_installation.py", "tests/test_packaging_metadata.py",
        "tests/test_info.py", "tests/test_reference.py", "tests/test_bf16_oracle.py",
        "tests/test_softmax_stats.py", "tests/test_row_layout.py", "tests/test_offsets.py",
        "tests/test_full_kernel.py", "tests/test_cuda.py",
        *sorted(str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_multiquery*.py")),
    ]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("MPLBACKEND", "Agg")
    command = [sys.executable, "-m", "pytest", "-q", "--disable-warnings", *files, *sys.argv[1:]]
    print("Implementation/functional gate; historical frozen-release audit is separate.", flush=True)
    print("Command:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
