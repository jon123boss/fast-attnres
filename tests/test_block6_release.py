"""Regression checks for the protected block6 release gate."""

import json
import shutil
from pathlib import Path

import pytest

from scripts import build_release
from scripts import verify_block6_release as block6

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def receipt():
    return json.loads((ROOT / block6.QUALIFICATION).read_bytes())


@pytest.mark.parametrize(
    ("path", "replacement", "error"),
    [
        (("release_version",), "2.2.0", "schema 1 for release 2.2.1"),
        (("parity", "tokens"), 4096, "parity geometry"),
        (("parity", "cases", 0, "forward_reads"), 0, "parity result"),
        (("parity", "cases", 3, "grouped_reductions"), 0, "parity result"),
        (("eval_smoke", "grad_enabled"), True, "no-grad"),
        (
            ("benchmark", "first_microbatch_absolute_loss_difference"),
            float("inf"),
            "loss difference",
        ),
        (
            ("benchmark", "first_microbatch_relative_gradient_l2_errors", "bias"),
            float("nan"),
            "gradient errors",
        ),
        (("benchmark", "runs", 0, "grouped_reductions_per_backward"), 8, "grouped reductions"),
        (("benchmark", "runs", 1, "optimizer_step_seconds"), [3.0, 3.1], "three positive"),
        (("benchmark", "runs", 1, "peak_allocated_gib"), 40.0, "measured H100 receipt"),
        (("benchmark", "direct_to_grouped_step_ratio"), 1.0, "speedup"),
    ],
)
def test_invalid_qualification_is_rejected(receipt, path, replacement, error):
    section = receipt
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = replacement
    with pytest.raises(ValueError, match=error):
        block6._verify_receipt(json.dumps(receipt).encode())


def test_receipt_accepts_reformatted_benchmark_and_optional_forward_reads(receipt):
    for case in receipt["parity"]["cases"]:
        case.pop("forward_reads", None)
    assert (
        block6._verify_receipt(json.dumps(receipt, sort_keys=True).encode())
        == receipt["tested_wheel"]
    )


def test_parity_requires_four_distinct_cases(receipt):
    receipt["parity"]["cases"][1] = receipt["parity"]["cases"][0].copy()
    with pytest.raises(ValueError, match="all four"):
        block6._verify_receipt(json.dumps(receipt).encode())


@pytest.mark.parametrize(
    ("name", "error"),
    [
        (block6.TESTED_WHEEL, "wheel SHA-256 differs"),
        ("src/attnres/__init__.py", "checkout package differs.*__init__"),
        (
            "src/attnres/_kernels/idlr_block_training.py",
            "checkout package differs.*idlr_block_training",
        ),
        ("src/attnres/unmeasured.py", "checkout package inventory differs"),
    ],
)
def test_qualification_is_bound_to_tested_wheel_and_runtime(tmp_path, name, error):
    shutil.copytree(ROOT / block6.EVIDENCE_DIR, tmp_path / block6.EVIDENCE_DIR)
    shutil.copytree(ROOT / "src/attnres", tmp_path / "src/attnres")
    qualification = block6.verify_qualification(tmp_path)
    assert qualification.audit["tested_wheel"]["version"] == "2.2.0+block6"
    with (tmp_path / name).open("ab") as stream:
        stream.write(b"\n# changed after qualification\n")
    with pytest.raises(ValueError, match=error):
        block6.verify_qualification(tmp_path)


def test_protected_release_rejects_skip_evidence_audit(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "fast-attnres"\nversion = "2.2.1"\n', encoding="utf-8"
    )
    with pytest.raises(build_release.ReleaseError, match="requires evidence verification"):
        build_release.build_release(
            tmp_path, tmp_path / "dist", tmp_path / "results/final_sweep", verify_evidence=False
        )


def test_final_sweep_for_220_still_calls_historical_verifier(tmp_path, monkeypatch):
    from scripts import verify_final_release

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "fast-attnres"\nversion = "2.2.0"\n', encoding="utf-8"
    )

    def historical_verifier(root, _work):
        assert root == tmp_path
        raise ValueError("historical verifier called")

    monkeypatch.setattr(verify_final_release, "verify_release", historical_verifier)
    with pytest.raises(build_release.ReleaseError, match="historical verifier called"):
        build_release.build_release(tmp_path, tmp_path / "dist", tmp_path / "results/final_sweep")
