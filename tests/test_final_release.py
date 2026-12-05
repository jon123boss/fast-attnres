"""A release may change version metadata, never unmeasured runtime behavior."""
from pathlib import Path
import shutil

import pytest

from scripts.verify_final_release import verify_candidate_runtime, verify_runtime


def test_v210_release_matches_measured_runtime(final_measured_source, v210_runtime):
    root = Path(__file__).resolve().parents[1]
    result = verify_candidate_runtime(root, final_measured_source / "src/attnres", runtime=v210_runtime)
    assert result["version_only_changes"] == ["__init__.py"]


@pytest.mark.parametrize("mutation", ["kernel", "extra", "evidence", "archive"])
def test_multiquery_release_rejects_unmeasured_changes(tmp_path, final_measured_source, mutation, v210_runtime):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(v210_runtime, tmp_path / "src/attnres")
    shutil.copytree(root / "results/multiquery_h100", tmp_path / "results/multiquery_h100")
    if mutation == "kernel":
        target = tmp_path / "src/attnres/_kernels/multiquery.py"
    elif mutation == "extra":
        target = tmp_path / "src/attnres/unknown.py"
    elif mutation == "evidence":
        target = tmp_path / "results/multiquery_h100/query_count_steps.json"
    else:
        target = tmp_path / "results/multiquery_h100/measured-source.tar.gz"
    with target.open("ab") as stream:
        stream.write(b"\n# changed\n")
    with pytest.raises(ValueError, match="runtime|artifact"):
        verify_candidate_runtime(tmp_path, final_measured_source / "src/attnres")


@pytest.mark.parametrize("mutation", ["kernel", "extra", "missing", "initializer"])
def test_release_rejects_unmeasured_changes(tmp_path, mutation):
    measured, current = tmp_path / "measured", tmp_path / "current"
    measured.mkdir()
    (measured / "__init__.py").write_text('__version__ = "1.0.0"\nfrom .kernel import call\n')
    (measured / "kernel.py").write_text('def call(): return 1\n')
    shutil.copytree(measured, current)
    (current / "__init__.py").write_text('__version__ = "2.0.0"\nfrom .kernel import call\n')
    assert verify_runtime(current, measured)["status"] == "passed"
    if mutation == "missing":
        (current / "kernel.py").unlink()
    elif mutation == "extra":
        (current / "extra.py").write_text("# new runtime\n")
    else:
        target = current / ("kernel.py" if mutation == "kernel" else "__init__.py")
        target.write_text(target.read_text() + 'raise RuntimeError("changed")\n')
    with pytest.raises(ValueError, match="runtime"):
        verify_runtime(current, measured)


def test_idlr_freeze_rejects_changed_or_added_runtime(tmp_path):
    from scripts.verify_idlr_release import verify_source
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "src/attnres", tmp_path / "src/attnres", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "validation").mkdir()
    shutil.copy(root / "validation/frozen.json", tmp_path / "validation/frozen.json")
    assert verify_source(tmp_path) == verify_source(root)
    extra = tmp_path / "src/attnres/extra.py"
    extra.touch()
    with pytest.raises(ValueError, match="frozen inventory"):
        verify_source(tmp_path)
    extra.unlink()
    (tmp_path / "src/attnres/idlr.py").write_bytes(b"# changed")
    with pytest.raises(ValueError, match="frozen inventory"):
        verify_source(tmp_path)


def test_installed_idlr_wheel_has_its_own_measured_receipt():
    from scripts.verify_idlr_release import verify_sealed_measurement
    receipt = verify_sealed_measurement(Path(__file__).resolve().parents[1])
    assert receipt["version"] == "2.1.0+idlr.7" and receipt["passed_cases"] == 10


@pytest.mark.parametrize("mutation", ["stale_wheel", "missing_adjoint", "unused_history", "group_not_launched"])
def test_installed_idlr_rejects_mixed_or_incomplete_cases(tmp_path, mutation):
    import json
    from scripts.verify_idlr_release import ORACLE, verify_installed_oracle
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / ORACLE).read_bytes())
    name = "b4r128s9n4096" if mutation == "unused_history" else "b4r256s5"
    if mutation == "group_not_launched":
        name = "b4r256s12"
    case = report["cases"][name]
    if mutation == "stale_wheel":
        case["wheel_sha256"] = "0" * 64
    elif mutation == "group_not_launched":
        case["compiled_backward"]["launches"]["_history_backward"] = 0
    elif mutation == "unused_history":
        del case["probes"]["compiled_discard_state"]
    else:
        del case["probes"]["last_read_plus_partial"]
    changed = tmp_path / "oracle.json"
    changed.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=name):
        verify_installed_oracle(root, changed)


@pytest.mark.parametrize("mutation", ["tied_gain", "fixed_read"])
def test_installed_inference_rejects_wrong_dispatch_or_replay(tmp_path, mutation):
    import gzip
    import json
    from scripts.verify_idlr_release import INFERENCE, RECEIPT, verify_inference

    root = Path(__file__).resolve().parents[1]
    evidence = json.loads(gzip.decompress((root / INFERENCE).read_bytes()))
    row = evidence["cases"]["b8n256"]
    if mutation == "tied_gain":
        row["checks"]["eager"]["tied_gain"]["auto_prefix_calls"] = 1
    else:
        row["fp64_cross_replay"]["fixed"]["direct"][6]["two_phase"]["above_point"] = 1
    (tmp_path / "src").symlink_to(root / "src", target_is_directory=True)
    path = tmp_path / INFERENCE
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(evidence).encode()))
    with pytest.raises(ValueError, match="b8n256"):
        verify_inference(tmp_path, json.loads((root / RECEIPT).read_bytes()))


def test_extended_optional_term_receipt_retains_scalar_gain_miss(tmp_path):
    import gzip
    import json
    from scripts.verify_idlr_release import OPTIONAL_TERMS, digest, verify_optional_terms

    root = Path(__file__).resolve().parents[1]
    evidence = json.loads(gzip.decompress((root/OPTIONAL_TERMS).read_bytes()))
    report = json.loads(evidence["report_json"])
    case, = [r for r in report["cases"] if r["rms_failures"]]
    case["rms_failures"] = []
    evidence["report_json"] = json.dumps(report)
    evidence["report_sha256"] = digest(evidence["report_json"].encode())
    (tmp_path/"src").symlink_to(root/"src", target_is_directory=True)
    path = tmp_path/OPTIONAL_TERMS
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(evidence).encode()))
    with pytest.raises(ValueError, match="recorded RMS failure"):
        verify_optional_terms(tmp_path, {"gpu": report["runtime"]["gpu"]})
