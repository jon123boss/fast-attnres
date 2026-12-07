"""A release may change version metadata, never unmeasured runtime behavior."""
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

from scripts.verify_final_release import verify_candidate_runtime, verify_runtime


@pytest.fixture(scope="session")
def v220_release_root(tmp_path_factory):
    """Validate the historical IDLR receipts against their exact tagged source."""
    checkout = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("fast-attnres-v220")
    archive = work / "release.tar"
    root = work / "v2.2.0"
    root.mkdir()
    with archive.open("wb") as stream:
        subprocess.run(
            ["git", "archive", "8ca3bdf26b55a3f182713a8baee971aca9eb4f0c",
             "src", "validation", "results/idlr_h100", "README.md", "LICENSE", "NOTICE"],
            cwd=checkout, stdout=stream, check=True,
        )
    with tarfile.open(archive) as stream:
        stream.extractall(root, filter="data")
    return root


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


def test_idlr_freeze_rejects_changed_or_added_runtime(v220_release_root, tmp_path):
    from scripts.verify_idlr_release import verify_source
    root = v220_release_root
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


def test_installed_idlr_wheel_has_its_own_measured_receipt(v220_release_root):
    from scripts.verify_idlr_release import verify_sealed_measurement
    receipt = verify_sealed_measurement(v220_release_root)
    assert receipt["version"] == "2.1.0+idlr.11" and receipt["passed_cases"] == 10


def test_public_release_requires_a_paired_speedup():
    from scripts.verify_idlr_speed import strict_speed

    baseline = [1.0] * 30
    assert strict_speed(baseline, [0.99] * 30, 1, "fixture")["paired"]["ci_high"] < 1
    with pytest.raises(ValueError, match="speedup is unresolved"):
        strict_speed(baseline, [0.9, 1.08] * 15, 1, "fixture")


@pytest.mark.parametrize("mutation", ["stale_wheel", "missing_adjoint", "unused_history", "group_not_launched"])
def test_installed_idlr_rejects_mixed_or_incomplete_cases(v220_release_root, tmp_path, mutation):
    import json
    from scripts.verify_idlr_release import ORACLE, read_oracle, verify_installed_oracle
    root = v220_release_root
    report = json.loads(read_oracle(root / ORACLE))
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
def test_installed_inference_rejects_wrong_dispatch_or_replay(v220_release_root, tmp_path, mutation):
    import gzip
    import json
    from scripts.verify_idlr_release import INFERENCE, RECEIPT, verify_inference

    root = v220_release_root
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
        identity = json.loads((root / RECEIPT).read_bytes())["inference"]
        verify_inference(tmp_path, identity, site=identity["installed_site"])


def test_extended_optional_term_receipt_rejects_scalar_gain_miss(v220_release_root, tmp_path):
    import gzip
    import json
    from scripts.verify_idlr_release import OPTIONAL_TERMS, RECEIPT, digest, verify_optional_terms

    root = v220_release_root
    evidence = json.loads(gzip.decompress((root / OPTIONAL_TERMS).read_bytes()))
    report = json.loads(evidence["report_json"])
    case, = [r for r in report["cases"] if r["reads"] == 8 and r["gain"] == "scalar"
             and not r["bias"] and r["rms_norm"]]
    case["rms_failures"].append({"edge": "gain", "rms": 4e-6, "ref": 7e-6})
    evidence["report_json"] = json.dumps(report)
    evidence["report_sha256"] = digest(evidence["report_json"].encode())
    (tmp_path / "src").symlink_to(root / "src", target_is_directory=True)
    path = tmp_path / OPTIONAL_TERMS
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(evidence).encode(), mtime=0))
    with pytest.raises(ValueError, match="missing or failing case"):
        verify_optional_terms(tmp_path, json.loads((root / RECEIPT).read_bytes()))


def test_installed_oracle_gzip_retains_measured_json_digest(v220_release_root, tmp_path):
    import gzip
    import json
    from scripts.verify_idlr_release import ORACLE, RECEIPT, digest, read_oracle

    root = v220_release_root
    archive = root / ORACLE
    raw = read_oracle(archive)
    assert archive.suffixes[-2:] == [".json", ".gz"] and not archive.with_suffix("").exists()
    assert digest(raw) == json.loads((root / RECEIPT).read_bytes())["oracle_sha256"]
    changed = tmp_path / archive.name
    changed.write_bytes(gzip.compress(raw, mtime=42))
    with pytest.raises(ValueError, match="gzip header"):
        read_oracle(changed)


def test_refined_idlr_retains_v210_operator_bytes(v220_release_root):
    from scripts.verify_idlr_release import verify_legacy_lineage, verify_source

    root = v220_release_root
    files = verify_source(root)
    assert "attnres/_kernels/routed_candidates.py" not in files
    assert verify_legacy_lineage(root, files)
    files["attnres/_kernels/fixed_tail_sources.py"] = "0" * 64
    with pytest.raises(ValueError, match="shipped v2.1.0 operator"):
        verify_legacy_lineage(root, files)


def test_historical_inference_cannot_be_claimed_as_a_current_wheel_run(v220_release_root):
    import json
    from scripts.verify_idlr_release import RECEIPT, verify_inference

    root = v220_release_root
    receipt = json.loads((root / RECEIPT).read_bytes())
    if receipt["inference"]["kind"] == "historical_identical_inference_code":
        with pytest.raises(ValueError, match="current wheel|identity differs"):
            verify_inference(root, receipt)


@pytest.mark.parametrize("module", ["_kernels/idlr_group_inference.py", "__init__.py"])
def test_historical_inference_rejects_refrozen_code_drift(v220_release_root, tmp_path, module):
    import json
    from scripts.verify_idlr_release import digest, verify_historical_inference_runtime

    root = v220_release_root
    shutil.copytree(root / "src/attnres", tmp_path / "src/attnres", ignore=shutil.ignore_patterns("__pycache__"))
    relative = "src/attnres/" + module
    path = tmp_path / relative
    path.write_bytes(path.read_bytes() + b"\n# drift\n")
    frozen = json.loads((root / "validation/frozen.json").read_bytes())
    frozen[relative] = digest(path.read_bytes())
    (tmp_path / "validation").mkdir()
    (tmp_path / "validation/frozen.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="measured .9 runtime"):
        verify_historical_inference_runtime(tmp_path)


def test_installed_source_list_rejects_skipped_gradient_case(v220_release_root, tmp_path):
    import json
    import xml.etree.ElementTree as ET
    from scripts.verify_idlr_release import RECEIPT, SOURCE_LIST, SOURCE_LIST_XML, digest, verify_source_list

    root = v220_release_root
    xml = ET.fromstring((root / SOURCE_LIST_XML).read_bytes())
    ET.SubElement(xml.find(".//testcase"), "skipped")
    raw = ET.tostring(xml)
    report = json.loads((root / SOURCE_LIST).read_bytes())
    report["junit_sha256"] = digest(raw)
    (tmp_path / SOURCE_LIST).parent.mkdir(parents=True)
    (tmp_path / SOURCE_LIST).write_text(json.dumps(report))
    (tmp_path / SOURCE_LIST_XML).write_bytes(raw)
    with pytest.raises(ValueError, match="missing or failing source-list"):
        verify_source_list(tmp_path, json.loads((root / RECEIPT).read_bytes()))
