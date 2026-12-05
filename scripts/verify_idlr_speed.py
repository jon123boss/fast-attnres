"""Verify the paired training speed gates required for the public IDLR release."""
import json
import math
from pathlib import Path
import statistics

from benchmarks.statistics import paired_ratio_bootstrap
from scripts.verify_idlr_release import digest, require, verify_source

SPEED = "results/idlr_h100/release_speed.json"
RELEASED_FULL = "2c03e6bf2e0c7c71e3e0fda647fd781fe8d2785b41e2141e3ace8a8cc07392d2"


def strict_speed(before, after, seed, label):
    require(all(math.isfinite(t) and t > 0 for group in (before, after) for t in group),
            f"{label}: nonpositive or nonfinite samples")
    pair = paired_ratio_bootstrap(before, after, seed=seed)
    require(pair["ci_high"] < 1, f"{label}: speedup is unresolved")
    return {"median_ms": [statistics.median(before), statistics.median(after)], "paired": pair}


def verify_speed_gates(root, measurement):
    root = Path(root)
    path = root / SPEED
    frozen = json.loads((root / "validation/frozen.json").read_bytes())
    require(path.is_file() and digest(path.read_bytes()) == frozen.get(SPEED),
            "missing or unsealed H100 speed evidence")
    rows = json.loads(path.read_bytes())
    current = verify_source(root)
    current_full = current["attnres/_kernels/fla_full_sources.py"]
    kernels = {name: current[f"attnres/{name}"] for name in (
        "idlr.py", "_kernels/idlr_block_training.py", "_kernels/routed.py",
    )}
    results = {}
    for policy in ("default", "matched"):
        label = f"legacy-wheel11-{policy}"
        row = rows[label]
        require(row["status"] == "measured" and "H100" in row["device"]
                and row["wheel_sha256"] == measurement["wheel_sha256"]
                and row["source_sha256"] == {"release": RELEASED_FULL, "patch": current_full}
                and row["workload"]["name"] == "single_full_list"
                and [row["workload"][key] for key in ("sources", "tokens", "width", "rank")]
                    == [49, 2048, 1024, 1024]
                and row["same_inputs"] and row["same_stream"] and row["one_graph_contains_both_arms"]
                and row["fixture_restored"] and row["changed_input_and_repeatability_passed"]
                and bool(row["launches"]) == (policy == "matched")
                and len(row["release_ms"]) == len(row["patch_ms"]) == 40,
                f"{label}: workload or provenance differs")
        results[label] = strict_speed(row["release_ms"], row["patch_ms"], row["seed"], label)
    for reads in (4, 8):
        label = f"wheel11-b{reads}-current-static-r1024"
        row = rows[label]
        require("H100" in row["gpu"] and row["version"] == measurement["version"]
                and row["wheel_sha256"] == measurement["wheel_sha256"]
                and row["runtime_sha256"] == measurement["runtime_sha256"]
                and row["idlr_source_sha256"] == kernels
                and row["baseline_kernel_sha256"] == current_full
                and row["harness_sha256"] == digest((root / "benchmarks/idlr_training.py").read_bytes())
                and [row[key] for key in ("reads", "layers", "width", "tokens", "batch", "baseline_rank", "idlr_rank")]
                    == [reads, 24, 1024, 1024, 2, 1024, 256]
                and row["baseline_route"] == "static" and row["idlr_storage"] == "list"
                and row["history"] == "block" and row["timing"] == "graph"
                and row["finite_gradients"] and row["adamw_steps_per_replay"] == 1,
                f"{label}: workload or provenance differs")
        before, after = row["results"]["optimizer_step"]["samples_ms"]
        require(len(before) == len(after) == 30, f"{label}: incomplete training update pairs")
        results[label] = strict_speed(before, after, row["seed"], label)
    return results
