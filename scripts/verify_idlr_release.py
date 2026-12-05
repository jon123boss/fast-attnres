"""Verify the active checkout against the installed H100 wheel and its FP64 oracle."""
import argparse
import base64
import csv
from email.parser import BytesParser
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


VERSION = "2.1.0+idlr.11"
RELEASE_VERSION = "2.2.0"
SITE = "idlr-wheel11"
VARIANT = "wheel11"
CASES = {
    "b4r64s5": (4, 64, 5), "b8r256s5": (8, 256, 5),
    "b8r64s5": (8, 64, 5), "b4r256s5": (4, 256, 5),
    "b4r256s8": (4, 256, 8), "b4r256s12": (4, 256, 12),
    "b4r64s1": (4, 64, 1), "b8r256s9": (8, 256, 9),
    "b4r128s9n4096": (4, 128, 9), "b8r128s5n4096": (8, 128, 5),
}
RECEIPT = "validation/idlr-measured.json"
ORACLE = "validation/performance_sources/idlr-installed-oracle.json.gz"
ORACLE_SOURCE = "validation/performance_sources/idlr-oracle.py.gz"
INFERENCE = "validation/performance_sources/idlr-installed-inference.json.gz"
OPTIONAL_TERMS = "validation/performance_sources/idlr-optional-terms.json.gz"
SOURCE_LIST = "validation/performance_sources/idlr-source-list-fp64.json"
SOURCE_LIST_XML = "validation/performance_sources/idlr-source-list-fp64.xml"
HISTORICAL_SITE = "idlr-wheel9"
HISTORICAL_INFERENCE = {
    "kind": "historical_identical_inference_code",
    "version": "2.1.0+idlr.9",
    "installed_site": HISTORICAL_SITE,
    "build_commit": "882a7a2194766ac518568b85649794a8696b6d4f",
    "wheel_sha256": "ebcad4a58657712010d057255e0ddb673411d712e3108f339f138830e95b6ed5",
    "runtime_sha256": "2f055bd23d04b2d66234e6bd4f2efb7eb2c50a3454f4c4f80e8c40a5ed262fb7",
    "archive_sha256": "03f8cdc6f57a8bc38c33aee7e525df1e8abfae6a12fe01a5a7ea9ecc2a497dda",
    "json_sha256": "884c8e4a67563e9447d564619fa4323ccf51df0e160071dca5278559b99a4c7f",
}



def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_source(root):
    """Require every package member, including typing files, in the active freeze."""
    frozen = json.loads((root / "validation/frozen.json").read_bytes())
    actual = {p.relative_to(root / "src").as_posix(): digest(p.read_bytes())
              for p in (root / "src/attnres").rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    expected = {name.removeprefix("src/"): value for name, value in frozen.items()
                if name.startswith("src/attnres/")}
    require(actual and actual == expected, "current IDLR runtime differs from its frozen inventory")
    require("attnres/_kernels/routed_candidates.py" not in actual,
            "retired experimental routing kernel present")
    return actual


def verify_archive(root, wheel_file, files, *, version=VERSION):
    """Check wheel contents and each RECORD entry against the checkout."""
    prefix = f"fast_attnres-{version}.dist-info/"
    with zipfile.ZipFile(wheel_file) as wheel:
        members = wheel.namelist()
        records = list(csv.reader(wheel.read(prefix+"RECORD").decode().splitlines()))
        require(len(members) == len(set(members)) == len(records)
                and {r[0] for r in records} == set(members), "wheel RECORD inventory differs")
        require({p for p in members if not p.startswith(prefix)} == set(files),
                "unexpected wheel contents")
        for name, checksum, size in records:
            data = wheel.read(name)
            if name == prefix+"RECORD":
                require((checksum, size) == ("", ""), "malformed RECORD self-entry")
                continue
            encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            require(checksum == "sha256="+encoded and size == str(len(data)), f"wheel RECORD differs: {name}")
            if name in files:
                require(digest(data) == files[name], f"packaged source differs: {name}")
        for notice in ("LICENSE","NOTICE"):
            require(wheel.read(prefix+"licenses/"+notice) == (root/notice).read_bytes(), f"wheel {notice} differs")
        require("fast-attnres-info = attnres.info:main" in wheel.read(prefix+"entry_points.txt").decode().splitlines(),
                "packaged console entry point differs")
        meta = BytesParser().parsebytes(wheel.read(prefix+"METADATA"))
        require(meta["Name"] == "fast-attnres" and meta["Version"] == version,
                "wheel package metadata differs")
        if version == RELEASE_VERSION:
            require(meta.get_payload(decode=True) == (root/"README.md").read_bytes(),
                    "wheel packaged README differs")


def runtime_with_version(root, version):
    """Reconstruct the measured inventory with only the version literal changed."""
    files = verify_source(root)
    init = "attnres/__init__.py"
    current = (root / "src" / init).read_bytes()
    line = f'__version__ = "{RELEASE_VERSION}"'.encode()
    require(current.splitlines().count(line) == 1, "unexpected package version declaration")
    files[init] = digest(current.replace(line, f'__version__ = "{version}"'.encode(), 1))
    return files


def read_oracle(path):
    """Hash and validate the exact uncompressed JSON for both archival and external inputs."""
    raw = Path(path).read_bytes()
    if Path(path).suffix != ".gz":
        return raw
    require(raw[:4] == b"\x1f\x8b\x08\x00" and raw[4:8] == bytes(4),
            "oracle gzip header contains variable metadata")
    return gzip.decompress(raw)


def verify_installed_oracle(root, oracle=None, *, wheel_file=None):
    """Return the evidence receipt after checking the complete installed-wheel matrix."""
    root = Path(root)
    path = Path(oracle) if oracle else root / ORACLE
    require(path.is_file(), f"missing independent installed IDLR measurement: {path}")
    raw = read_oracle(path)
    report = json.loads(raw)
    wheel = report["installed_wheel"]
    require(report["variant"] == VARIANT and report["site"] == SITE
            and report["version"] == wheel["version"] == VERSION
            and "H100" in report["gpu"], "wrong oracle variant, hardware or package version")
    files = runtime_with_version(root, VERSION)
    runtime_sha = digest(json.dumps(files, sort_keys=True).encode())
    legacy_sha = verify_legacy_lineage(root, files)
    require(re.fullmatch(r"[0-9a-f]{64}", wheel["wheel_sha256"]), "malformed wheel archive hash")
    if wheel_file is not None:
        require(digest(Path(wheel_file).read_bytes()) == wheel["wheel_sha256"], "wheel archive differs from measurement")
        verify_archive(root, wheel_file, files)
    require(wheel["runtime_files"] == files and wheel["runtime_sha256"] == runtime_sha,
            "installed wheel differs from frozen checkout")
    require(report["gates"] == [.05, .05, 1e-6, .05] and report["seed"] == 51302,
            "oracle bounds or fixture seed changed")
    require(set(report["cases"]) == set(CASES), "incomplete IDLR shape matrix")
    require(report["summary"] == dict(passed=len(CASES), failed=0, error=0, running=0), "incomplete IDLR oracle")
    implementation = {path.removeprefix("attnres/"): sha for path, sha in files.items()
                      if path == "attnres/idlr.py" or
                      (Path(path).parent.as_posix() == "attnres/_kernels" and path.endswith(".py"))}
    implementation_id = digest(json.dumps(implementation, sort_keys=True).encode())
    require(report["implementation_hashes"].get(implementation_id) == implementation,
            "measured implementation hashes differ")
    require(re.fullmatch(r"[0-9a-f]{64}", report["harness"]), "invalid oracle source hash")
    for name, (reads, rank, sources) in CASES.items():
        row = report["cases"][name]
        large = name.endswith("n4096")
        scalar = name in ("b4r64s1", "b8r256s9")
        tied_bias = name == "b8r256s9"
        shape = [4096 if large else 2048, 1536 if large else 1024, rank, sources, reads]
        require(row["status"] == "passed" and row["shape"] == shape
                and row["config"] == [reads, rank, sources, scalar, scalar, tied_bias]
                and row["harness"] == report["harness"] and row["sources"] == implementation_id
                and row["wheel_sha256"] == wheel["wheel_sha256"]
                and row["wheel_runtime_sha256"] == runtime_sha, f"{name}: case provenance differs")
        names = {f"read{i}" for i in range(reads)}
        outputs = row["outputs"]
        require(set(outputs) == names | {"history_out", "last_write"} and
                all(v["passed"] is True for v in outputs.values()) and
                all(outputs[k]["bitwise_expected"] is True for k in ("history_out", "last_write")),
                f"{name}: missing or failing outputs")
        probes = row["probes"]
        edges = sources + int(sources > 1) + reads + (1 if scalar else reads) + (1 if tied_bias else reads) + 2
        expected_probes = names | {"full", "reads_only", "history_only", "explicit_zeros",
                                   "partial_only", "last_read_plus_partial"}
        grouped = name in ("b4r256s8", "b4r256s12")
        if grouped or name in ("b4r256s5", "b8r256s5"):
            counts = row.get("compiled_backward", {}).get("launches", {})
            expected = {"_history_backward": int(grouped), "_backward": reads}
            require(row.get("compiled_backward", {}).get("passed") is True and
                    all(counts.get(k, 0) == v for k,v in expected.items()),
                    f"{name}: compiled backward dispatch differs")
        if large or grouped:
            discarded = row.get("discarded_state_outputs", {})
            require(set(discarded) == names and all(v["passed"] is True for v in discarded.values()),
                    f"{name}: missing or failing discarded-state outputs")
            expected_probes.add("compiled_discard_state")
        require(set(probes) == expected_probes and
                all(p["checked"] == edges and p["missing"] == 0 and p["failures"] == {}
                    for p in probes.values()), f"{name}: missing or failing adjoints")
    return {"version": VERSION, "gpu": report["gpu"], "wheel_sha256": wheel["wheel_sha256"], "oracle_sha256": digest(raw),
            "oracle_harness_sha256": report["harness"], "runtime_sha256": runtime_sha,
            "passed_cases": len(CASES), "legacy_v4_proof_sha256": legacy_sha}


def verify_legacy_lineage(root, files):
    """Bind the unchanged legacy operators to the retained .4 measurement."""
    frozen = json.loads((root / "validation/frozen.json").read_bytes())
    legacy = (root / "validation/frozen-2.1.0.json").read_bytes()
    require(digest(legacy) == "4821a115a373fd4f49b4a8b1730bffd6ef28d06fc2b6bd7a3868e6ebeb0be0e5",
            "v2.1.0 legacy inventory differs")
    # Root exports include IDLR. The H100 full-source change is checked against its .4 proof below.
    exceptions = {"attnres/__init__.py", "attnres/__init__.pyi", "attnres/_kernels/fla_full_sources.py"}
    v210 = {k[4:]: v for k, v in json.loads(legacy).items() if k.startswith("src/attnres/")}
    require(all(files.get(k) == v for k,v in v210.items() if k not in exceptions),
            "shipped v2.1.0 operator differs from its archived bytes")
    # These .6 paths retain their measured bytes across the IDLR source-list additions.
    preserved_names = (v210.keys() - {"attnres/__init__.py", "attnres/__init__.pyi"}) | {
        "attnres/_kernels/idlr_inference.py", "attnres/_kernels/multiquery_inference.py",
        "attnres/_kernels/routed_ops.py", "attnres/experimental.py", "attnres/routing.py",
    }
    preserved = {k: files.get(k) for k in preserved_names}
    require(digest(json.dumps(preserved, sort_keys=True).encode()) ==
            "0f78320046358f4ed09580c7227237ecb67526ed20e1f179b4e3904ab92b47b9",
            "preserved package inventory differs from .6")
    path = "validation/performance_sources/idlr4-legacy-h100.json.gz"
    archive = (root / path).read_bytes()
    require(digest(archive) == frozen[path],
            "historical .4 legacy proof differs")
    raw = gzip.decompress(archive)
    legacy = json.loads(raw)
    require(legacy["workload"]["name"] == "single_full_list" and legacy["status"] == "measured"
            and legacy["fixture_restored"] and legacy["changed_input_and_repeatability_passed"]
            and legacy["source_sha256"]["patch"] == files["attnres/_kernels/fla_full_sources.py"],
            "historical .4 legacy proof does not bind the shipped operator")
    return digest(raw)


def verify_inference(root, receipt, *, site=SITE):
    raw = gzip.decompress((root / INFERENCE).read_bytes())
    evidence = json.loads(raw)
    cases = evidence["cases"]
    sources = {Path(k).name:digest(v.encode()) for k,v in evidence["sources"].items()}
    require(set(cases) == {f"b{b}n{n}" for b in (4, 8) for n in (1, 256)},
            "incomplete installed inference matrix")
    if site == SITE:
        require(sources.get("installed.py") == "9d6f24456476c6ce08863e619b581eab6ed0a97563ae1edf358bf61ae3257521",
                "inference harness was not run against the current wheel")
    for case, row in cases.items():
        b, n = map(int, case[1:].split("n"))
        args = row["arguments"]
        require(row["passed"] and row["wheel_sha256"] == receipt["wheel_sha256"]
                and row["runtime_sha256"] == receipt["runtime_sha256"] and row["installed_site"] == site
                and row["source"] == digest((root/"src/attnres/idlr.py").read_bytes())
                and Path(args["output"]).name == f"train3-v{site.removeprefix('idlr-wheel')}-inference-{b}-{n}-{receipt['wheel_sha256']}.json"
                and [int(args[k]) for k in ("reads","sources","width","rank","tokens","batch","groups","seed")]
                == [b,8,1024,64,n,1,1,19757] and args["training"] == "False",
                f"{case}: inference measurement identity differs")
        expected_sources = ("installed.py", "public_step.py", "check.py", "replay.py", "windows.py")
        require(row["harnesses"] == {k: sources[k] for k in expected_sources},
                f"{case}: retained inference harness differs")
        checks = row["checks"]
        launches = checks["compiled_launches"]
        require(checks["changed_input_bitwise_forced"] and launches["_mix_history"] == 1
                and launches["_merge"] == b-1 and checks["flat_callback_shape"] == [n,1024],
                f"{case}: compiled automatic route differs")
        expected_auto = {"vector"}
        if b == 4:
            expected_auto.add("scalar")
            if n == 256:
                expected_auto.add("tied_scalar_gain")
        eager = checks["eager"]
        require(set(eager) == {"vector","scalar","scalar_key","tied_scalar_gain","tied_gain","tied_bias","fully_tied_scalar"}
                and all(v["shape"] == [1,n,1024] and v["callback_count"] == b and v["bitwise_forced"]
                        and v["auto_prefix_calls"] == int(k in expected_auto) for k,v in eager.items()),
                f"{case}: callback or gain dispatch differs")
        strategies = row["strategies"]
        require(set(strategies) == {"direct","auto","two_phase"} and
                all(len(v["us"]) == 36 for v in strategies.values()) and
                all(strategies[k]["ratio"]["ci_high"] < 1 for k in ("auto","two_phase")),
                f"{case}: incomplete public timing or unresolved gain")
        replay = row["fp64_cross_replay"]
        require(replay["reads"] == b and replay["shape"] == [8,1,n,1024,64] and replay["seed"] == 19757
                and len(replay["live_reads"]) == len(replay["live_writes"]) == b
                and set(replay["fixed"]) == {"direct","two_phase"} and replay["auto_bitwise_two_phase"]
                and all([r["site"] for r in rows] == list(range(b)) and
                        all(r["cross"]["above_point"] == 0 and
                            all(r[k]["above_point"] == 0 and r[k]["rms"] <= 1e-6 + .05*r[k]["reference_rms"]
                                for k in ("direct","two_phase")) for r in rows)
                        for rows in replay["fixed"].values()),
                f"{case}: fixed-write FP64 replay differs")
        for live in replay["live_reads"]:
            points = live["violations"]
            require(len({tuple(p["index"]) for p in points}) == len(points) == live["above_point"]
                    and all(abs(p["auto"]-p["direct"]) > .05 + .05*abs(p["direct"]) for p in points),
                    f"{case}: recorded live nonlinear discrepancy differs")
    return digest(raw)


def verify_historical_inference_runtime(root, *, historical_wheel=None):
    """Reconstruct the measured .9 inventory from the entire checked-out package."""
    files = runtime_with_version(root, HISTORICAL_INFERENCE["version"])
    # IDLRBlock imports this module only for compiled training with gradients enabled.
    files["attnres/_kernels/idlr_block_training.py"] = "19b41c95eec9caba7dd24b2abc7b1fec2148663605ea9920c5ccef408ed10eb8"
    require(digest(json.dumps(files, sort_keys=True).encode()) == HISTORICAL_INFERENCE["runtime_sha256"],
            "inference files differ from the measured .9 runtime")
    if historical_wheel is not None:
        require(digest(Path(historical_wheel).read_bytes()) == HISTORICAL_INFERENCE["wheel_sha256"],
                "historical .9 wheel archive differs")
        with zipfile.ZipFile(historical_wheel) as archive:
            observed = {p: digest(archive.read(p)) for p in archive.namelist() if p.startswith("attnres/")}
        require(observed == files, "historical .9 wheel package inventory differs")


def verify_source_list(root, receipt):
    raw = (root/SOURCE_LIST).read_bytes()
    report = json.loads(raw)
    xml = (root/SOURCE_LIST_XML).read_bytes()
    require(all(report[k] == receipt[k] for k in ("version", "wheel_sha256", "runtime_sha256"))
            and report["label"] == "source-list-fp64" and report["pytest_status"] == 0
            and report["junit_sha256"] == digest(xml), "source-list installed-wheel evidence differs")
    suites = ET.fromstring(xml).findall("testsuite")
    require(len(suites) == 1 and suites[0].attrib == report["summary"], "source-list suite summary differs")
    suite = suites[0]
    expected = {"4-8-False-True", "4-1-False-True", "4-4-True-True", "4-8-True-False",
                "4-12-False-True", "eight-separate", "eight-singleton", "eight-repeat", "eight-unnormalized"}
    cases = suite.findall("testcase")
    require(all(suite.get(k) == "0" for k in ("errors", "failures", "skipped"))
            and suite.get("tests") == str(len(cases)) == str(len(expected))
            and all(c.get("classname") == "tests.test_idlr_source_training"
                    and all(c.find(k) is None for k in ("failure", "error", "skipped")) for c in cases)
            and {c.get("name") for c in cases} == {f"test_real_shape_history_gradients[{k}]" for k in expected},
            "missing or failing source-list gradient case")
    return {"passed": len(cases), "receipt_sha256": digest(raw), "junit_sha256": digest(xml)}


def verify_optional_terms(root, receipt):
    """Verify the extended matrix, including the normalized scalar-gain edge."""
    raw = gzip.decompress((root / OPTIONAL_TERMS).read_bytes())
    evidence = json.loads(raw)
    require(digest(evidence["report_json"].encode()) == evidence["report_sha256"]
            and set(evidence["sources"]) == {"shard_checks.py", "source_id.py", "windows.py", "optional_installed.py", "release.json"}
            and {k: digest(v.encode()) for k, v in evidence["sources"].items()} == evidence["source_hashes"],
            "extended optional-term report or probe sources differ")
    report = json.loads(evidence["report_json"])
    rt = report["runtime"]
    files = ("idlr.py", "_kernels/idlr_block_training.py", "_kernels/fla_full_sources.py")
    require(report["variant"] == "stock" and rt["version"] == VERSION and rt["gpu"] == receipt["gpu"]
            and rt["root"].endswith(f"/{SITE}/src/attnres")
            and report["wheel_sha256"] == receipt["wheel_sha256"]
            and report["runtime_sha256"] == receipt["runtime_sha256"]
            and digest(json.dumps(report["runtime_files"], sort_keys=True).encode()) == receipt["runtime_sha256"]
            and rt["source_hashes"] == {p: digest((root / "src/attnres" / p).read_bytes()) for p in files},
            "extended optional-term probe used a different runtime")
    keys = ("reads", "gain", "bias", "rms_norm", "deterministic")
    rows = {tuple(r[k] for k in keys): r for r in report["cases"]}
    matrix = {(b,g,bias,rms,False) for b in (4,8) for g in (None,"scalar","vector")
              for bias in (False,True) for rms in (False,True)}
    matrix.update((b,"vector",True,True,True) for b in (4,8))
    require(len(report["cases"]) == len(matrix) and set(rows) == matrix
            and report["passed"] == len(matrix) and report["failed"] == 0
            and all(row["rms_failures"] == [] for row in rows.values()),
            "extended optional-term matrix contains a missing or failing case")
    return dict(sha256=digest(raw), passed=len(matrix), failed=0)



def verify_sealed_measurement(root, oracle=None, *, wheel_file=None, historical_wheel=None):
    receipt = verify_installed_oracle(root, oracle, wheel_file=wheel_file)
    path = root / RECEIPT
    frozen = json.loads((root / "validation/frozen.json").read_bytes())
    require(path.is_file() and digest(path.read_bytes()) == frozen.get(RECEIPT),
            "installed IDLR evidence receipt has not been sealed")
    sealed = json.loads(path.read_bytes())
    kind = sealed["inference"]["kind"]
    if kind == "historical_identical_inference_code":
        verify_historical_inference_runtime(root, historical_wheel=historical_wheel)
        sha = verify_inference(root, HISTORICAL_INFERENCE, site=HISTORICAL_SITE)
        require(digest((root/INFERENCE).read_bytes()) == HISTORICAL_INFERENCE["archive_sha256"]
                and sha == HISTORICAL_INFERENCE["json_sha256"], "historical .9 inference archive differs")
        receipt["inference"] = HISTORICAL_INFERENCE.copy()
    else:
        require(kind == "current_wheel", "unknown inference evidence kind")
        sha = verify_inference(root, receipt)
        receipt["inference"] = {"kind": kind, "version": VERSION, "installed_site": SITE,
                                "wheel_sha256": receipt["wheel_sha256"], "runtime_sha256": receipt["runtime_sha256"]}
    receipt["inference_sha256"] = sha
    receipt["optional_terms"] = verify_optional_terms(root, receipt)
    receipt["source_list_fp64"] = verify_source_list(root, receipt)
    require(receipt == sealed, "installed IDLR evidence receipt differs")
    for name in (INFERENCE, OPTIONAL_TERMS, SOURCE_LIST, SOURCE_LIST_XML):
        require(digest((root/name).read_bytes()) == frozen.get(name), f"frozen measurement differs: {name}")
    archive = root / ORACLE
    require(digest(archive.read_bytes()) == frozen.get(ORACLE)
            and digest(read_oracle(archive)) == receipt["oracle_sha256"]
            and not archive.with_suffix("").exists(), "active compressed oracle or inventory differs")
    archived = (root / ORACLE_SOURCE).read_bytes()
    require(digest(archived) == frozen.get(ORACLE_SOURCE) and
            digest(gzip.decompress(archived)) == receipt["oracle_harness_sha256"],
            "retained oracle source differs from the measured harness")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--oracle", type=Path, help="Raw installed-wheel oracle JSON, plain or gzip")
    parser.add_argument("--wheel", type=Path, help="Also verify the exact measured wheel archive bytes")
    parser.add_argument("--historical-wheel", type=Path, help="Check the historical .9 inference wheel against its measured inventory")
    args = parser.parse_args()
    print(json.dumps(verify_sealed_measurement(args.root, args.oracle, wheel_file=args.wheel,
                                               historical_wheel=args.historical_wheel), indent=2))
