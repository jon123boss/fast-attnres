#!/usr/bin/env python3
"""Verify final evidence and bind a release to its measured runtime, offline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_runtime(package, measured):
    """Accept a version-only metadata change; all other bytes must match."""
    package, measured = Path(package), Path(measured)
    inventory = lambda root: {p.relative_to(root).as_posix(): p for p in root.rglob("*")
                              if p.is_file() and p.suffix != ".pyc"}
    current, original = inventory(package), inventory(measured)
    require(current.keys() == original.keys(), "runtime file inventory differs from measured source")
    version = re.compile(rb'^__version__ = "([0-9]+\.[0-9]+\.[0-9]+)"$', re.M)
    changed = []
    for name in sorted(current):
        actual, expected = current[name].read_bytes(), original[name].read_bytes()
        if actual == expected:
            continue
        require(name == "__init__.py", f"unmeasured runtime change: {name}")
        require(len(version.findall(actual)) == len(version.findall(expected)) == 1,
                "runtime version must be a single literal")
        require(version.sub(b'__version__ = "VERSION"', actual)
                == version.sub(b'__version__ = "VERSION"', expected),
                "unmeasured runtime change in __init__.py")
        changed.append(name)
    return {"status": "passed", "version_only_changes": changed,
            "runtime_files": {name: sha256(path) for name, path in sorted(current.items())}}


def extract_evidence(root, destination):
    """Check the archive and every member before exposing source or reports."""
    root, destination = Path(root), Path(destination)
    evidence = root / "results/final_sweep"
    manifest = json.loads((evidence / "manifest.json").read_text())
    require(manifest["schema"] == "attnres.final_sweep_bundle.v2"
            and manifest["status"] == "audited", "unexpected final evidence manifest")
    archive = evidence / "evidence.tar.gz"
    require(archive.stat().st_size == manifest["archive_bytes"]
            and sha256(archive) == manifest["archive_sha256"], "final evidence archive hash differs")
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        require(len(members) == len(manifest["files"])
                and {m.name for m in members} == set(manifest["files"]), "archive inventory differs")
        for member in members:
            path = Path(member.name)
            require(member.isfile() and not path.is_absolute() and ".." not in path.parts,
                    f"unsafe archive member: {member.name}")
            data = stream.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest() == manifest["files"][member.name],
                    f"archive member hash differs: {member.name}")
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return destination / "evidence"


def verify_candidate_runtime(root, historical):
    """Bind additive multi-query code to its own measured snapshot."""
    root, historical = Path(root), Path(historical)
    evidence = root / "results/multiquery_h100"
    manifest = json.loads((evidence / "manifest.json").read_text())
    require(manifest["schema"] == "attnres.multiquery_release.v1", "invalid multi-query schema")
    for name, digest in manifest["artifacts"].items():
        require(Path(name).name == name, "unsafe multi-query artifact path")
        require(sha256(evidence / name) == digest, f"multi-query artifact differs: {name}")
    release = json.loads((evidence / "release-qualification.json").read_text())
    require(release["status"] == "passed" and release["full_suite"]["failed"] == 0,
            "release qualification did not pass")
    for name, digest in release["runtime_files"].items():
        require(sha256(root / "src/attnres" / name) == digest,
                f"release qualification runtime differs: {name}")
    archive = evidence / "release-qualification.tar.gz"
    require(sha256(archive) == release["archive_sha256"], "release qualification archive differs")
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        require(len(members) == len(release["files"])
                and {m.name for m in members} == set(release["files"]),
                "release qualification inventory differs")
        for member in members:
            require(member.isfile(), "release qualification member is not a file")
            data = stream.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest() == release["files"][member.name],
                    f"release qualification member differs: {member.name}")
            if member.name in release["required_successful_exits"]:
                require(data.strip() == b"0", f"failed release gate: {member.name}")
        require(set(release["required_successful_exits"]) <= set(release["files"]),
                "missing release gate status")
    with tarfile.open(evidence / "qualification.tar.gz") as stream:
        members = stream.getmembers()
        require(len(members) == len(manifest["qualification_files"])
                and {m.name for m in members} == set(manifest["qualification_files"]),
                "multi-query qualification inventory differs")
        for member in members:
            require(member.isfile() and Path(member.name).name == member.name,
                    "unsafe multi-query qualification member")
            data = stream.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest() == manifest["qualification_files"][member.name],
                    f"multi-query qualification member differs: {member.name}")
            if member.name.endswith(".exit"):
                require(data.strip() == b"0", f"failed multi-query gate: {member.name}")
    archive = evidence / "measured-source.tar.gz"
    require(sha256(archive) == manifest["source_archive_sha256"], "multi-query source hash differs")
    with tempfile.TemporaryDirectory(prefix="multiquery-source-") as temporary:
        measured = Path(temporary)
        with tarfile.open(archive) as stream:
            members = stream.getmembers()
            require(len(members) == len(manifest["source_files"])
                    and {m.name for m in members} == set(manifest["source_files"]),
                    "multi-query source inventory differs")
            for member in members:
                path = Path(member.name)
                require(member.isfile() and not path.is_absolute() and ".." not in path.parts,
                        "unsafe multi-query source member")
                data = stream.extractfile(member).read()
                require(hashlib.sha256(data).hexdigest() == manifest["source_files"][member.name],
                        f"multi-query source member differs: {member.name}")
                target = measured / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        identity = verify_runtime(root / "src/attnres", measured / "src/attnres")
    # Only root exports and version metadata differ in the historical runtime.
    # Their complete new bytes are already bound to the multi-query snapshot above.
    preserved = []
    for path in historical.rglob("*"):
        if not path.is_file() or path.suffix == ".pyc":
            continue
        relative = path.relative_to(historical)
        if relative.as_posix() in {"__init__.py", "__init__.pyi"}:
            continue
        require((root / "src/attnres" / relative).read_bytes() == path.read_bytes(),
                f"historical single-query runtime differs: {relative}")
        preserved.append(relative.as_posix())
    identity["historical_single_query_files"] = sorted(preserved)
    identity["multiquery_evidence_manifest_sha256"] = sha256(evidence / "manifest.json")
    return identity


def verify_release(root, work):
    root, work = Path(root).resolve(), Path(work).resolve()
    evidence = extract_evidence(root, work)
    identity = verify_candidate_runtime(root, evidence / "sources/final78/runner/src/attnres")
    sys.path.insert(0, str(root))
    from benchmarks.source_identity import package_digest
    manifest = json.loads((root / "results/final_sweep/manifest.json").read_text())
    require(package_digest(evidence / "sources/final78/runner/src/attnres")
            == manifest["candidate_package_sha256"], "measured package identity differs")
    command = [sys.executable, "-m", "benchmarks.final_sweep_report"]
    for prefix, phase in (("", "final78"), ("headline-", "final74"), ("completion-", "final80")):
        command += [f"--{prefix}source", str(evidence / "sources" / phase)]
        for gpu in ("H100", "B200"):
            command += [f"--{prefix}{gpu.lower()}", str(evidence / "runs" / gpu / phase)]
    output = work / "reproduced"
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    subprocess.run(command + ["--output", str(output)], cwd=root, env=environment, check=True)
    for name in ("audit.json", "rank_comparison.json", "hero_projection.json"):
        require((root / "results/final_sweep" / name).read_bytes() == (output / name).read_bytes(),
                f"final evidence does not reproduce: {name}")
    identity["measured_package_sha256"] = manifest["candidate_package_sha256"]
    identity["release_package_sha256"] = package_digest(root / "src/attnres")
    identity["evidence_archive_sha256"] = manifest["archive_sha256"]
    (work / "release-audit.json").write_text(json.dumps(identity, indent=2) + "\n")
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.work:
        result = verify_release(args.root, args.work)
    else:
        with tempfile.TemporaryDirectory(prefix="final-release-") as temporary:
            result = verify_release(args.root, Path(temporary))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
