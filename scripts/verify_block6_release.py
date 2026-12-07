"""Verify the H100 block6 qualification and runtime sources for Fast-AttnRes 2.2.1."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import stat
import zipfile
from dataclasses import dataclass
from email.parser import BytesParser
from hashlib import sha256
from pathlib import Path
from statistics import median
from sys import float_info

RELEASE_VERSION = "2.2.1"
TESTED_VERSION = "2.2.0+block6"
TESTED_WHEEL_SHA256 = "0c9ef2f59978a212bb141b8bde06e22138ecef3588f87a73f1f7f3a628eac883"
# SHA-256 of block6-h100-benchmark.json after canonical JSON serialization.
BENCHMARK_SHA256 = "e9bf16f56c4f3773693a1ad1abadef79c09fbd0cbbce479264a38221be8ff86c"
EVIDENCE_DIR = "results/idlr_h100/block6-qualification"
QUALIFICATION = f"{EVIDENCE_DIR}/qualification.json"
TESTED_WHEEL = f"{EVIDENCE_DIR}/fast_attnres-{TESTED_VERSION}-py3-none-any.whl"
GPU = "NVIDIA H100 80GB HBM3"
BATCH = [16, 2048]
INIT = "attnres/__init__.py"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    _require(len(value) == len(pairs), "duplicate key in qualification JSON")
    return value


def _read_regular(path: Path) -> bytes:
    _require(stat.S_ISREG(path.lstat().st_mode), f"expected a regular file: {path}")
    return path.read_bytes()


def _object(value: object, keys: set[str], label: str) -> dict:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"{label} fields differ from the block6 qualification schema")
    return value


def _finite(value: object) -> bool:
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def _verify_benchmark(value: object) -> None:
    _require(isinstance(value, dict), "block6 benchmark must be an object")
    _require(
        value.get("gpu") == GPU
        and value.get("batch_shape_per_microbatch") == BATCH
        and value.get("tokens_per_update") == 262144
        and value.get("data_on_gpu") is True,
        "block6 benchmark geometry differs",
    )
    difference = value.get("first_microbatch_absolute_loss_difference")
    errors = _object(
        value.get("first_microbatch_relative_gradient_l2_errors"),
        {"gain", "bias", "backbone"},
        "block6 gradient errors",
    )
    _require(
        _finite(difference) and 0 <= difference <= 0.01,
        "invalid block6 first-microbatch loss difference",
    )
    _require(
        all(_finite(error) and 0 <= error <= 0.06 for error in errors.values()),
        "invalid block6 first-microbatch gradient errors",
    )
    runs = value.get("runs")
    _require(isinstance(runs, list) and len(runs) == 2, "expected two block6 benchmark arms")
    for run, arm, reductions in zip(
        runs, ("boundary-aligned-zero-ab-direct", "boundary-aligned-zero-ab"), (0, 8)
    ):
        _require(
            isinstance(run, dict)
            and run.get("arm") == arm
            and type(run.get("grouped_reductions_per_backward")) is int
            and run["grouped_reductions_per_backward"] == reductions,
            f"unexpected benchmark arm or grouped reductions for {arm}",
        )
        timings = run.get("optimizer_step_seconds")
        losses = run.get("step_losses")
        _require(
            isinstance(timings, list)
            and len(timings) == 3
            and all(_finite(t) and t > 0 for t in timings)
            and run.get("median_seconds") == median(timings),
            f"{arm} requires three positive measured timings and their median",
        )
        _require(
            isinstance(losses, list)
            and len(losses) == 3
            and all(map(_finite, losses))
            and _finite(run.get("first_microbatch_loss")),
            f"invalid measured losses for {arm}",
        )

    direct, grouped = runs
    _require(
        difference == abs(direct["first_microbatch_loss"] - grouped["first_microbatch_loss"]),
        "block6 first-microbatch loss difference does not match the measured losses",
    )
    ratio = value.get("direct_to_grouped_step_ratio")
    _require(
        _finite(ratio)
        and ratio > 1
        and ratio == direct["median_seconds"] / grouped["median_seconds"],
        "block6 benchmark must show a speedup consistent with the measured medians",
    )
    _require(
        sha256(_canonical_json(value)).hexdigest() == BENCHMARK_SHA256,
        "block6 benchmark differs from the measured H100 receipt",
    )


def _verify_receipt(raw: bytes) -> dict:
    receipt = _object(
        json.loads(raw, object_pairs_hook=_unique_object),
        {"schema", "release_version", "tested_wheel", "parity", "benchmark", "eval_smoke"},
        "block6 qualification",
    )
    _require(
        type(receipt["schema"]) is int
        and receipt["schema"] == 1
        and receipt["release_version"] == RELEASE_VERSION,
        "qualification must use schema 1 for release 2.2.1",
    )
    tested = receipt["tested_wheel"]
    _require(
        tested == {"version": TESTED_VERSION, "sha256": TESTED_WHEEL_SHA256},
        "qualification does not identify the pinned block6 wheel",
    )
    parity = _object(
        receipt["parity"],
        {"gpu", "tokens", "width", "rank", "reads", "passed", "cases"},
        "block6 parity",
    )
    geometry = {key: value for key, value in parity.items() if key != "cases"}
    _require(
        _canonical_json(geometry)
        == _canonical_json(
            {"gpu": GPU, "tokens": 32768, "width": 1024, "rank": 128, "reads": 6, "passed": True}
        ),
        "block6 parity geometry or status differs",
    )
    cases = parity["cases"]
    _require(isinstance(cases, list) and len(cases) == 4, "expected four block6 parity cases")
    combinations = set()
    for case in cases:
        _require(isinstance(case, dict), "expected a block6 parity case object")
        sources, zero_ab = case.get("sources"), case.get("zero_ab")
        _require(
            type(sources) is int and sources in (1, 8) and type(zero_ab) is bool,
            "invalid block6 parity sources or zero_ab",
        )
        expected = {"sources": sources, "zero_ab": zero_ab, "grouped_reductions": 1, "passed": True}
        if "forward_reads" in case:
            expected["forward_reads"] = 5 if sources == 1 else 6
        _require(
            _canonical_json(case) == _canonical_json(expected),
            f"invalid block6 parity result for sources={sources}, zero_ab={zero_ab}",
        )
        combinations.add((sources, zero_ab))
    _require(len(combinations) == 4, "block6 parity requires all four source/zero_ab combinations")
    _require(
        _canonical_json(receipt["eval_smoke"])
        == _canonical_json(
            {"batch": BATCH, "compiled": True, "grad_enabled": False, "finite": True}
        ),
        "expected a finite, compiled no-grad block6 evaluation at batch shape 16 x 2048",
    )
    _verify_benchmark(receipt["benchmark"])
    return tested


def _wheel_sources(data: bytes, version: str) -> dict[str, bytes]:
    prefix = f"fast_attnres-{version}.dist-info/"
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        members = wheel.infolist()
        names = {member.filename for member in members}
        _require(len(names) == len(members), "duplicate wheel archive members")
        for member in members:
            name = member.filename
            _require(
                member.orig_filename == name
                and "\\" not in name
                and not {"", ".", ".."}.intersection(name.split("/"))
                and stat.S_IFMT(member.external_attr >> 16) in (0, stat.S_IFREG),
                f"unexpected wheel archive member: {name}",
            )
        files = {name: wheel.read(name) for name in names}

    metadata = BytesParser().parsebytes(files.get(prefix + "METADATA", b""))
    tags = BytesParser().parsebytes(files.get(prefix + "WHEEL", b""))
    _require(
        metadata.get_all("Name") == ["fast-attnres"]
        and metadata.get_all("Version") == [version]
        and tags.get_all("Tag") == ["py3-none-any"]
        and tags.get_all("Root-Is-Purelib") == ["true"],
        f"invalid wheel metadata for {version}",
    )
    record_name = prefix + "RECORD"
    _require(record_name in files, "wheel RECORD is missing")
    records = sorted(csv.reader(io.StringIO(files[record_name].decode("utf-8"), newline="")))
    expected = [[record_name, "", ""]]
    for name, content in files.items():
        if name != record_name:
            digest = base64.urlsafe_b64encode(sha256(content).digest()).decode().rstrip("=")
            expected.append([name, f"sha256={digest}", str(len(content))])
    _require(records == sorted(expected), "wheel RECORD inventory or digest differs")
    return {name: content for name, content in files.items() if not name.startswith(prefix)}


def _compare_sources(actual: dict[str, bytes], expected: dict[str, bytes], label: str) -> None:
    _require(
        actual.keys() == expected.keys(),
        f"{label} inventory differs from the tested wheel "
        f"(missing: {sorted(expected.keys() - actual.keys())}, "
        f"extra: {sorted(actual.keys() - expected.keys())})",
    )
    for name, content in expected.items():
        _require(actual[name] == content, f"{label} differs from the tested wheel: {name}")


@dataclass(frozen=True)
class Qualification:
    evidence_files: dict[str, bytes]
    release_sources: dict[str, bytes]
    audit: dict[str, object]


def verify_qualification(root: Path) -> Qualification:
    """Validate the receipts and bind the checkout to the pinned wheel's package."""
    evidence_dir = root
    for part in EVIDENCE_DIR.split("/"):
        evidence_dir = evidence_dir / part
        _require(
            stat.S_ISDIR(evidence_dir.lstat().st_mode),
            f"expected a real evidence directory: {evidence_dir}",
        )
    inputs = {name: _read_regular(root / name) for name in (QUALIFICATION, TESTED_WHEEL)}
    tested = _verify_receipt(inputs[QUALIFICATION])
    candidate = inputs[TESTED_WHEEL]
    _require(
        sha256(candidate).hexdigest() == TESTED_WHEEL_SHA256, "tested block6 wheel SHA-256 differs"
    )
    expected = _wheel_sources(candidate, TESTED_VERSION)
    init, changes = re.subn(
        rb'(?m)^__version__ = "' + re.escape(TESTED_VERSION.encode()) + rb'"(?=\r?$)',
        f'__version__ = "{RELEASE_VERSION}"'.encode(),
        expected.get(INIT, b""),
    )
    _require(changes == 1, "tested block6 wheel has an unexpected version declaration")
    expected[INIT] = init

    package = root / "src" / "attnres"
    for directory in (package.parent, package):
        _require(stat.S_ISDIR(directory.lstat().st_mode), f"expected a real directory: {directory}")
    actual = {}
    for path in sorted(package.rglob("*")):
        if "__pycache__" in path.relative_to(package).parts:
            continue
        if not stat.S_ISDIR(path.lstat().st_mode):
            actual[path.relative_to(package.parent).as_posix()] = _read_regular(path)
    _compare_sources(actual, expected, "checkout package")
    audit = {
        "schema": "attnres.block6_release_audit.v1",
        "release_version": RELEASE_VERSION,
        "tested_wheel": tested,
        "qualification_sha256": sha256(inputs[QUALIFICATION]).hexdigest(),
        "benchmark_canonical_sha256": BENCHMARK_SHA256,
        "verified_package_files": len(expected),
    }
    return Qualification(inputs, expected, audit)


def verify_release_wheel(wheel: Path, qualification: Qualification) -> dict[str, object]:
    """Check the built wheel against the same package bytes as the checkout."""
    _require(
        wheel.name == f"fast_attnres-{RELEASE_VERSION}-py3-none-any.whl",
        f"unexpected release wheel name: {wheel.name}",
    )
    data = _read_regular(wheel)
    _compare_sources(
        _wheel_sources(data, RELEASE_VERSION),
        qualification.release_sources,
        "release wheel package",
    )
    return {
        **qualification.audit,
        "status": "verified",
        "release_wheel_sha256": sha256(data).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="checkout containing src/attnres and the qualification inputs",
    )
    parser.add_argument("--wheel", type=Path, help="built release wheel to verify")
    args = parser.parse_args()
    try:
        qualification = verify_qualification(args.root.resolve())
        audit = (
            verify_release_wheel(args.wheel, qualification)
            if args.wheel is not None
            else {**qualification.audit, "status": "qualification_verified"}
        )
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
