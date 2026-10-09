"""Run interpreter/custom-op arithmetic checks in an isolated validation process."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_multiquery_interpreter_and_executed_aot_smoke(tmp_path):
    pytest.importorskip("triton")
    root = Path(__file__).resolve().parents[1]
    evidence = tmp_path / "interpreter.json"
    environment = {**os.environ, "TRITON_INTERPRET": "1"}
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "interpret_multiquery.py"),
         "--smoke", "--output", str(evidence)],
        cwd=root, env=environment, text=True, capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(evidence.read_text())
    assert report["failed"] == 0 and report["passed"] == 13
    assert report["status"] == "passed_surrogate_only"
    assert "native CUDA execution" in report["not_qualified"]
    overlay = report["validation_only_cpu_registration"]
    assert overlay["public_cpu_rejection_verified"]
    assert overlay["total_actual_interpreter_body_executions"] == {"forward": 12, "backward": 12}
    aot = [case for case in report["cases"] if "aot_fullgraph" in case["name"]]
    assert len(aot) == 3
    assert all(case["metrics"]["actual_interpreter_body_executions"] ==
               {"forward": 2, "backward": 2} for case in aot)
    assert report["bf16_conversion_probe"]["observed_rule"] in (
        "truncate_mantissa", "round_to_nearest_even"
    )
