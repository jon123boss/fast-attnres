"""Reproducible qualification and GPU timing for the multi-query extension.

The benchmark never labels logical tensor traffic as measured DRAM traffic.
Every timed arm first passes an independent forward/backward oracle check.
Rows are checkpointed after each arm so that an expensive H100 campaign is
reviewable even if a later specialization fails or a job is interrupted.

Run ``python -m benchmarks.multiquery --help`` from the repository root.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import random
import shlex
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch._functorch import config as aot_config


STARTING_SHA = "658dc1bd5e1d3ad6db0da1d415b9871aaf2374f6"
SEED = 20261007
EPS = 2**-23
MODES = ("forward", "backward", "forward_backward")
STRATEGIES = ("auto", "online", "tiled", "routing")
TOLERANCE = {"rtol": 0.05, "atol": 0.05}


@dataclass(frozen=True)
class Case:
    """One operator shape; N is the product of all token dimensions."""

    mode: str = "dense"
    S: int = 49
    N: int = 256
    D: int = 1024
    R: int = 64
    M: int = 2
    E: int = 16
    container: str = "packed"
    output_layout: str = "query_major"
    strided: bool = False
    repeated_sources: bool = False
    uneven_ids: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"dense", "selected"}:
            raise ValueError("case mode must be dense or selected")
        if not (1 <= self.S <= 129 and self.N > 0 and 1 <= self.R <= self.D <= 8192):
            raise ValueError("case requires 1<=S<=129, N>0, 1<=R<=D<=8192")
        if not 1 <= self.M <= 16 or self.E < 1:
            raise ValueError("M/K must be in [1,16], E must be positive")
        if self.container not in {"packed", "list", "tuple"}:
            raise ValueError("container must be packed, list, or tuple")
        if self.output_layout not in {"query_major", "token_major"}:
            raise ValueError("unsupported output layout")

    @property
    def id(self) -> str:
        parts = [self.mode, f"S{self.S}", f"N{self.N}", f"D{self.D}", f"R{self.R}",
                 f"{'K' if self.mode == 'selected' else 'M'}{self.M}", self.container]
        if self.mode == "selected":
            parts.append(f"E{self.E}")
        elif self.output_layout == "token_major":
            parts.append("token_major")
        parts.extend(name for name, value in (("strided", self.strided),
                     ("repeated_sources", self.repeated_sources),
                     ("uneven_ids", self.uneven_ids)) if value)
        return "_".join(parts)


def matrix(profile: str = "smoke", *, rows: int = 256) -> list[Case]:
    """Coverage sweep and optional Cartesian campaign, with explicit axes.

    ``full`` crosses M/D/R at S=49, then sweeps S at D=1024/R=64.
    ``cartesian`` expands every requested S/D/R/M combination.  The cheaper
    smoke campaign covers every required axis but is not a Cartesian sweep.
    """
    if profile not in {"smoke", "full", "cartesian", "correctness"}:
        raise ValueError("profile must be smoke, full, cartesian, or correctness")
    if rows < 1:
        raise ValueError("rows must be positive")
    cases: list[Case] = []
    if profile in {"smoke", "correctness"}:
        shapes = ((1, 512, 16, 1), (25, 768, 32, 2), (37, 1024, 64, 3),
                  (49, 2048, 128, 4), (73, 512, 512, 6), (129, 4096, 64, 8),
                  (49, 1024, 64, 2), (49, 1024, 64, 4))
        for S, D, R, M in shapes:
            for container in ("packed", "list"):
                cases.append(Case(S=S, N=rows, D=D, R=R, M=M, container=container))
        for K in (1, 2):
            for container in ("packed", "list"):
                cases.append(Case(mode="selected", N=rows, M=K,
                                  container=container, uneven_ids=True))
    else:
        for M in (1, 2, 3, 4, 6, 8):
            for D in (512, 768, 1024, 2048, 4096):
                for R in (16, 32, 64, 128, D):
                    for S in ((1, 25, 37, 49, 73, 129) if profile == "cartesian" else (49,)):
                        for container in ("packed", "list"):
                            cases.append(Case(S=S, N=rows, D=D, R=R, M=M,
                                              container=container))
        if profile == "full":
            for S in (1, 25, 37, 49, 73, 129):
                for M in (1, 2, 3, 4, 6, 8):
                    for container in ("packed", "list"):
                        cases.append(Case(S=S, N=rows, M=M, container=container))
        for K in (1, 2):
            for D in (512, 768, 1024, 2048, 4096):
                for R in (16, 32, 64, 128, D):
                    for S in ((1, 25, 37, 49, 73, 129) if profile == "cartesian" else (49,)):
                        for container in ("packed", "list"):
                            cases.append(Case(mode="selected", S=S, N=rows, D=D,
                                              R=R, M=K, container=container,
                                              uneven_ids=True))
    if profile == "correctness":
        for mode, M in (("dense", 1), ("dense", 2), ("dense", 4),
                        ("dense", 16), ("selected", 2), ("selected", 16)):
            for container in ("packed", "list", "tuple"):
                cases.append(Case(mode=mode, S=5, N=7, D=37, R=7, M=M,
                                  container=container, strided=True,
                                  repeated_sources=container != "packed",
                                  output_layout="token_major", uneven_ids=True))
    return list({case.id: case for case in cases}.values())


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_cases(path: str | Path) -> list[Case]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw or any(not isinstance(item, dict) for item in raw):
        raise ValueError("case JSON must be a nonempty list of Case field mappings")
    cases = [Case(**item) for item in raw]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("case JSON contains duplicate case identifiers")
    return cases


def environment() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    try:
        import triton
        triton_version = triton.__version__
    except ImportError:
        triton_version = None
    try:
        current_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root,
            text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        current_sha, dirty = None, None
    source_paths = [*sorted((root / "src" / "attnres").rglob("*.py")),
                    root / "benchmarks" / "multiquery.py",
                    root / "scripts" / "qualify_multiquery.py",
                    root / "validation" / "multiquery_oracle.py"]
    result: dict[str, Any] = {
        "python": sys.version, "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch": str(torch.__version__), "triton": triton_version,
        "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "starting_sha": STARTING_SHA, "checkout_sha": current_sha,
        "working_tree_dirty": dirty,
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in source_paths if path.is_file()},
        "command": shlex.join([sys.executable, *sys.argv]),
        "pid": os.getpid(),
    }
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        p = torch.cuda.get_device_properties(device)
        result["gpu"] = {"name": p.name, "index": device,
                         "capability": list(torch.cuda.get_device_capability(device)),
                         "total_memory_bytes": p.total_memory,
                         "multiprocessors": p.multi_processor_count}
    return result


def logical_traffic(case: Case, arm: str, *, query_tile: int | None = None,
                    value_tile: int | None = None) -> dict[str, Any]:
    """Tensor-level forward accounting, never a DRAM measurement.

    Kernel implementations may coalesce tail-key reads with resident values.
    This accounting separates those terms instead of silently claiming such
    reuse.  Tiling metadata must be supplied before a tiled estimate is exact.
    """
    value_bytes = 2 * case.S * case.N * case.D
    key_bytes = 2 * case.S * case.N * case.R
    traversals: int | None
    normalization: int | None
    if arm in {"independent", "compiled_independent"}:
        traversals = case.M
        normalization = case.S * case.N * case.M
    elif arm in {"fused_online", "fused_routing"}:
        traversals = 1
        normalization = case.S * case.N
    elif arm == "fused_tiled" and query_tile is not None:
        traversals = math.ceil(case.M / query_tile)
        normalization = case.S * case.N * traversals
    else:
        traversals = None
        normalization = None
    return {
        "kind": "algorithmic valid-element lower bound; not measured hardware traffic",
        "input_source_bytes": value_bytes,
        "source_value_traversals": traversals,
        "source_value_read_bytes_estimate": value_bytes * traversals if traversals else None,
        "tail_key_read_bytes_if_separate": key_bytes * traversals if traversals else None,
        "key_normalizations_estimate": normalization,
        "query_parameter_bytes": 2 * (case.E if case.mode == "selected" else case.M) * case.R,
        "selected_query_gather_logical_bytes": 2 * case.N * case.M * case.R
                                                  if case.mode == "selected" else None,
        "selected_id_bytes": 8 * case.N * case.M if case.mode == "selected" else None,
        "output_bytes": 2 * case.N * case.M * case.D,
        "query_tile": query_tile, "value_tile": value_tile,
        "routing_value_tiles": math.ceil(case.D / value_tile) if value_tile else None,
        "notes": ["Counts valid elements, excludes padding, spills, and cache effects.",
                  "Compiler layout conversions may duplicate logical loads/reductions; inspect TTGIR/PTX and measure hardware traffic.",
                  "Routing-first uses a key pass followed by a value pass; key bytes are separate.",
                  "Source-list pointer records and gradient traffic are excluded.",
                  "Achieved DRAM bandwidth requires Nsight counters and is left null here."],
        "measured_dram_read_bytes": None, "measured_dram_write_bytes": None,
        "achieved_dram_bandwidth_GB_s": None, "achieved_TFLOPs": None,
    }


def launcher_workspace(case: Case, policy: Mapping[str, Any]) -> dict[str, Any]:
    """Named buffer footprints from the multi-query launchers, not peak memory."""
    forward = {"saved_fp32_output": 4 * case.N * case.M * case.D,
               "saved_inverse_rms": 4 * case.S * case.N,
               "saved_logits": 4 * case.S * case.N * case.M,
               "saved_softmax_statistics": 8 * case.N * case.M,
               "source_records": 24 * case.S if case.container != "packed" else 0}
    backward = {"partial_query_gradients": 4 * case.N * case.M * case.R,
                "source_and_gradient_records": 48 * case.S if case.container != "packed" else 0,
                "gradient_layout_copy": (2 * case.N * case.M * case.D
                                         if case.mode == "dense" and case.output_layout == "query_major"
                                         and case.N > 1 and case.M > 1 else 0),
                "delta": 4 * case.N * case.M if policy["backward"] == "staged" else 0,
                "dlogits": 4 * case.S * case.N * case.M if policy["backward"] == "staged" else 0,
                "sorted_ids_and_permutation": 16 * case.N * case.M if case.mode == "selected" else 0}
    return {"kind": "explicit launcher allocation footprints; not measured peak scratch",
            "forward_buffers_bytes": forward, "backward_additional_buffers_bytes": backward,
            "forward_buffer_sum_bytes": sum(forward.values()),
            "backward_additional_buffer_sum_bytes": sum(backward.values()),
            "unaccounted": ["ATen stable-sort internal workspace and public selected-ID validation temporaries.",
                            "Allocator rounding, non-affine source preparation, and live-buffer lifetimes.",
                            "Tensor/graph metadata and CUDA context allocations."],
            "notes": ["Output and returned gradient buffers are excluded.",
                      "Forward saved arrays remain live during backward when autograd needs them.",
                      "The public M=1 dense route uses the original operator; this formula is not used there."]}


def _storage_bytes(tensors: Any, *, excluding: set[tuple[str, int]] | None = None) -> int:
    seen = set() if excluding is None else set(excluding)
    total = 0
    def visit(value: Any) -> None:
        nonlocal total
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()
        elif isinstance(value, Mapping):
            for child in value.values():
                visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)
    visit(tensors)
    return total


def _make_inputs(case: Case, *, seed: int, device: str = "cuda") -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(seed)
    def leaf(shape: tuple[int, ...], *, grad: bool = True,
             feature_stride: bool = False) -> torch.Tensor:
        physical_shape = (*shape[:-1], shape[-1] * 2) if feature_stride else shape
        tensor = torch.randn(physical_shape, generator=generator, dtype=torch.bfloat16,
                             device=device)
        if feature_stride:
            tensor = tensor[..., ::2]
        return tensor.detach().requires_grad_(grad)
    if case.container == "packed":
        values: Any = leaf((case.S, case.N, case.D), feature_stride=case.strided)
        value_leaves = (values,)
    else:
        source_list = [leaf((case.N, case.D), feature_stride=case.strided)
                       for _ in range(case.S)]
        if case.repeated_sources and case.S > 1:
            source_list[-1] = source_list[0]
        values = tuple(source_list) if case.container == "tuple" else source_list
        value_leaves = tuple({id(v): v for v in source_list}.values())
    query = leaf(((case.M if case.mode == "dense" else case.E), case.R),
                 feature_stride=case.strided)
    with torch.no_grad():
        query.mul_(0.02)
    ids = None
    if case.mode == "selected":
        ids = torch.randint(case.E, (case.N, case.M), generator=generator,
                            dtype=torch.int64, device=device)
        if case.uneven_ids:
            # Last expert is deliberately unused; repeated slots and skewed
            # expert frequencies stress dQueryBank accumulation.
            ids.remainder_(max(1, case.E - 1))
            ids[:max(1, case.N // 2)] = 0
    output_shape = ((case.N, case.M, case.D)
                    if case.mode == "selected" or case.output_layout == "token_major"
                    else (case.M, case.N, case.D))
    return {"values": values, "query": query, "ids": ids,
            "upstream": leaf(output_shape, grad=False),
            "leaves": (*value_leaves, query)}


def _oracle(case: Case) -> Callable[..., torch.Tensor]:
    from validation.multiquery_oracle import multiquery_oracle, selected_oracle
    if case.mode == "dense":
        return lambda v, q, ids: multiquery_oracle(v, q, eps=EPS, scale=1.0,
                                                  output_layout=case.output_layout)
    return lambda v, q, ids: selected_oracle(v, q, ids, eps=EPS, scale=1.0)


def selected_per_slot_reference(values: Any, bank: torch.Tensor, ids: torch.Tensor,
                               *, eps: float = EPS, scale: float = 1.0) -> torch.Tensor:
    """Honest selected baseline: one gather and one per-token read per slot.

    The original static-query ``attnres`` cannot consume [N,R] queries.  This
    baseline therefore uses an explicit PyTorch per-token equation; it never
    evaluates all E experts and is never presented as the old optimized kernel.
    """
    if isinstance(values, (tuple, list)):
        values = torch.stack(tuple(values))
    S, D, R = values.shape[0], values.shape[-1], bank.shape[-1]
    token_shape = values.shape[1:-1]
    v = values.float().reshape(S, -1, D)
    # Share one FP32 bank edge across all slots. Gathering from BF16 first
    # rounds repeated-ID reductions (and each slot's bank gradient) before
    # their final accumulation, unlike the FP32-accumulating operator/oracle.
    bank_fp32 = bank.float()
    outputs = []
    for slot in range(ids.shape[-1]):
        query = bank_fp32[ids[..., slot]].reshape(-1, R)
        key = v[..., D - R:]
        key = key * torch.rsqrt(key.square().mean(-1, keepdim=True) + eps)
        logits = (key * query.unsqueeze(0)).sum(-1) * scale
        p = torch.softmax(logits, dim=0)
        outputs.append((p.unsqueeze(-1) * v).sum(0).to(values.dtype)
                       .reshape(*token_shape, D))
    return torch.stack(outputs, dim=-2)


def _load_external(spec: str) -> Callable[..., Any]:
    module, separator, attribute = spec.partition(":")
    if not separator or not module or not attribute:
        raise ValueError("external selected baseline must be 'module:callable'")
    result = getattr(importlib.import_module(module), attribute)
    if not callable(result):
        raise TypeError("external selected baseline is not callable")
    return result


def _functions(case: Case, strategies: Sequence[str], *, compiled: bool,
               external_selected: str | None = None) -> dict[str, Callable[..., Any]]:
    from attnres import attnres, attnres_multi, attnres_selected
    result: dict[str, Callable[..., Any]] = {}
    if case.mode == "dense":
        def independent(v: Any, q: torch.Tensor, ids: Any) -> torch.Tensor:
            outputs = [attnres(v, q[index], eps=EPS, scale=1.0) for index in range(case.M)]
            return torch.stack(outputs, dim=0 if case.output_layout == "query_major" else -2)
        result["independent"] = independent
        if compiled:
            result["compiled_independent"] = torch.compile(independent, fullgraph=True)
        for strategy in strategies:
            result[f"fused_{strategy}"] = (
                lambda v, q, ids, selected_strategy=strategy:
                attnres_multi(v, q, eps=EPS, scale=1.0, output_layout=case.output_layout,
                              strategy=selected_strategy))
    else:
        result["per_slot_reference"] = lambda v, q, ids: selected_per_slot_reference(v, q, ids)
        if compiled:
            result["compiled_per_slot_reference"] = torch.compile(
                result["per_slot_reference"], fullgraph=True)
        if external_selected:
            external = _load_external(external_selected)
            result["external_selected"] = lambda v, q, ids: external(v, q, ids, eps=EPS, scale=1.0)
        for strategy in strategies:
            result[f"fused_{strategy}"] = (
                lambda v, q, ids, selected_strategy=strategy:
                attnres_selected(v, q, ids, eps=EPS, scale=1.0, strategy=selected_strategy))
    if compiled:
        strategy = "auto" if "auto" in strategies else strategies[0]
        result[f"compiled_fused_{strategy}"] = torch.compile(result[f"fused_{strategy}"],
                                                             fullgraph=True)
    return result


def _call(function: Callable[..., Any], inputs: Mapping[str, Any]) -> torch.Tensor:
    return function(inputs["values"], inputs["query"], inputs["ids"])


def _errors(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"tensor contract mismatch: {actual.shape}/{actual.dtype} vs "
                             f"{expected.shape}/{expected.dtype}")
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        raise AssertionError("non-finite output or gradient")
    difference = (actual.detach().float() - expected.detach().float()).abs()
    result = {"max_abs": float(difference.max()) if difference.numel() else 0.0,
              "mean_abs": float(difference.mean()) if difference.numel() else 0.0,
              "relative_l2": float(difference.norm() /
                                   expected.detach().float().norm().clamp_min(1e-20))}
    torch.testing.assert_close(actual, expected, **TOLERANCE)
    return result


def qualify(case: Case, function: Callable[..., Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    expected = _call(_oracle(case), inputs)
    expected_grads = torch.autograd.grad(expected, inputs["leaves"], inputs["upstream"])
    actual = _call(function, inputs)
    actual_grads = torch.autograd.grad(actual, inputs["leaves"], inputs["upstream"])
    result = {"status": "passed", "oracle": "validation.multiquery_oracle",
              "tolerance": dict(TOLERANCE), "output": _errors(actual, expected),
              "gradients": [_errors(a, e) for a, e in zip(actual_grads, expected_grads)]}
    if case.mode == "selected" and case.uneven_ids and case.E > 1:
        unused = actual_grads[-1][-1]
        if bool(unused.any()):
            raise AssertionError("unused expert query gradient must be exactly zero")
        result["unused_expert_gradient_exactly_zero"] = True
    return result


def _phase(function: Callable[..., Any], inputs: Mapping[str, Any], mode: str
           ) -> Callable[[], Any]:
    if mode == "forward":
        def forward() -> torch.Tensor:
            with torch.no_grad():
                return _call(function, inputs)
        return forward
    if mode == "backward":
        # Build and retain the forward graph OUTSIDE every timed region.
        output = _call(function, inputs)
        return lambda: torch.autograd.grad(output, inputs["leaves"], inputs["upstream"],
                                           retain_graph=True)
    if mode == "forward_backward":
        def forward_backward() -> tuple[Any, ...]:
            output = _call(function, inputs)
            gradients = torch.autograd.grad(output, inputs["leaves"], inputs["upstream"])
            return output, gradients
        return forward_backward
    raise ValueError(f"unknown timing phase {mode}")


def _sample(function: Callable[[], Any]) -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = function()
    end.record()
    end.synchronize()
    elapsed = float(start.elapsed_time(end))
    del result
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError(f"invalid CUDA event duration {elapsed}")
    return elapsed


def _memory(function: Callable[[], Any]) -> dict[str, Any]:
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = function()
    torch.cuda.synchronize()
    peak, after = torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated()
    retained = _storage_bytes(result)
    del result
    return {"measurement": "PyTorch CUDA allocator; includes outputs and temporary tensors",
            "baseline_allocated_bytes": baseline, "peak_allocated_bytes": peak,
            "peak_increment_bytes": max(0, peak - baseline),
            "post_call_increment_bytes": after - baseline,
            "retained_result_storage_bytes": retained,
            "transient_peak_above_post_call_live_bytes": max(0, peak - after),
            "scratch_peak_exact_bytes": None,
            "scratch_note": "Allocator peak includes outputs; peak minus live bytes is not exact scratch.",
            "cuda_context_and_non_allocator_bytes_included": False}


def _saved_auxiliary(function: Callable[..., Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    saved: list[torch.Tensor] = []
    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor)
        return tensor
    inputs_storage = {(str(t.device), t.untyped_storage().data_ptr()) for t in inputs["leaves"]}
    if inputs["ids"] is not None:
        t = inputs["ids"]
        inputs_storage.add((str(t.device), t.untyped_storage().data_ptr()))
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = _call(function, inputs)
    result = {"saved_auxiliary_unique_storage_bytes": _storage_bytes(saved, excluding=inputs_storage),
              "saved_tensor_edges": len(saved),
              "measurement": "saved_tensors_hooks, excluding input storage; forward only"}
    del output
    saved.clear()
    return result


def _launch_profile(function: Callable[[], Any]) -> dict[str, Any]:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        output = function()
        torch.cuda.synchronize()
    del output
    kernels, copies = [], []
    for event in prof.events():
        if "CUDA" not in str(event.device_type).upper():
            continue
        row = {"name": event.name, "duration_us": float(event.time_range.elapsed_us())}
        if any(part in event.name.lower() for part in ("memcpy", "memset", "[memory]")):
            copies.append(row)
        else:
            kernels.append(row)
    return {"status": "measured", "method": "torch.profiler CUDA activities, separate from timing",
            "cuda_kernel_launches": len(kernels), "copy_or_memset_events": len(copies),
            "kernels": kernels, "copies": copies,
            "measured_occupancy": None, "measured_dram_read_bytes": None}


def _kernel_resources(function: Callable[[], Any], directory: Path) -> list[dict[str, Any]]:
    """Record exactly the warm JIT specializations selected by this call."""
    hooks, kernels, seen = [], [], set()
    try:
        for module_name, module in tuple(sys.modules.items()):
            if not module_name.startswith("attnres._kernels") or module is None:
                continue
            for name, wrapped in tuple(vars(module).items()):
                candidate = wrapped
                while not hasattr(candidate, "src") and hasattr(candidate, "fn"):
                    candidate = candidate.fn
                if id(candidate) in seen or not hasattr(candidate, "src") or not hasattr(candidate, "run"):
                    continue
                seen.add(id(candidate))
                original = candidate.run
                hooks.append((candidate, original))
                def record(*args: Any, _run=original, _name=f"{module_name}.{name}", **kwargs: Any) -> Any:
                    compiled = _run(*args, **kwargs)
                    if compiled is not None and hasattr(compiled, "asm"):
                        kernels.append((_name, compiled))
                    return compiled
                candidate.run = record
        output = function()
        torch.cuda.synchronize()
        del output
    finally:
        for candidate, original in hooks:
            candidate.run = original
    rows = []
    for name, kernel in kernels:
        folder = directory / kernel.hash
        folder.mkdir(parents=True, exist_ok=True)
        files = {}
        for extension in ("ttir", "ttgir", "llir", "ptx", "cubin"):
            content = kernel.asm.get(extension)
            if content is None:
                continue
            data = content if isinstance(content, bytes) else content.encode()
            path = folder / f"kernel.{extension}"
            path.write_bytes(data)
            files[extension] = {"path": str(path), "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest()}
        metadata = kernel.metadata
        row = {"python_kernel": name, "compiled_name": kernel.name, "hash": kernel.hash,
               "registers_per_thread": kernel.n_regs, "spills": kernel.n_spills,
               "shared_memory_per_cta_bytes": getattr(metadata, "shared", None),
               "num_warps": getattr(metadata, "num_warps", None),
               "files": files, "evidence": "compiler metadata after an actual CUDA launch",
               "measured_occupancy": None}
        rows.append(row)
    return rows


def graph_replays(case: Case, function: Callable[..., Any], inputs: Mapping[str, Any],
                  *, replays: int = 3) -> dict[str, Any]:
    """Changed-value/query/ID replays verify capture uses current tensor contents."""
    phase = _phase(function, inputs, "forward_backward")
    current, stream = torch.cuda.current_stream(), torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            warm = phase()
            del warm
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual, actual_gradients = phase()
    current.wait_stream(stream)
    errors = []
    for index in range(replays):
        with torch.no_grad():
            for source in inputs["leaves"][:-1]:
                source.mul_(0.97).add_(0.001 * (index + 1))
            inputs["query"].mul_(1.03)
            if inputs["ids"] is not None:
                inputs["ids"].add_(1).remainder_(case.E)
        graph.replay()
        torch.cuda.synchronize()
        expected = _call(_oracle(case), inputs)
        expected_gradients = torch.autograd.grad(expected, inputs["leaves"], inputs["upstream"])
        errors.append({"output": _errors(actual, expected),
                       "gradients": [_errors(a, e) for a, e in zip(actual_gradients, expected_gradients)]})
    return {"status": "passed", "changed_input_replays": replays,
            "changed_selected_ids": case.mode == "selected", "errors": errors}


def _quantile(samples: Sequence[float], q: float) -> float:
    values = sorted(samples)
    position = (len(values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def _measure_phases(function: Callable[..., Any], inputs: Mapping[str, Any], *,
                    warmup: int, samples: int, launch_profile: bool,
                    resources: Path | None) -> dict[str, Any]:
    phases: dict[str, Any] = {}
    for mode in MODES:
        step = _phase(function, inputs, mode)
        for _ in range(warmup):
            warmed = step()
            del warmed
        torch.cuda.synchronize()
        durations = [_sample(step) for _ in range(samples)]
        phases[mode] = {"samples_ms": durations, "median_ms": statistics.median(durations),
                        "p10_ms": _quantile(durations, 0.1),
                        "p90_ms": _quantile(durations, 0.9), "memory": _memory(step)}
        if launch_profile:
            try:
                phases[mode]["launch_profile"] = _launch_profile(step)
            except Exception as error:
                phases[mode]["launch_profile"] = {
                    "status": "unavailable", "reason": f"{type(error).__name__}: {error}"}
        if resources is not None:
            phases[mode]["compiler_resources"] = _kernel_resources(step, resources)
            phases[mode]["compiler_resource_capture_note"] = (
                "Captures JIT.run launches only; Inductor may call generated binaries directly. "
                "An empty list is unavailable evidence, not proof that no kernels launched.")
        del step
    return phases


def single_read_baseline(case: Case, *, seed: int, warmup: int, samples: int,
                         launch_profile: bool, resources: Path | None) -> dict[str, Any]:
    """Measure literal T_single with a [R] query leaf and no output assembly."""
    from attnres import attnres
    from validation.multiquery_oracle import multiquery_oracle
    inputs = _make_inputs(replace(case, M=1, output_layout="query_major"), seed=seed)
    query = inputs["query"][0].detach().clone().requires_grad_(True)
    inputs["query"] = query
    inputs["leaves"] = (*inputs["leaves"][:-1], query)
    inputs["upstream"] = inputs["upstream"][0].contiguous()
    function = lambda v, q, ids: attnres(v, q, eps=EPS, scale=1.0)
    row: dict[str, Any] = {"case": asdict(case), "case_id": case.id, "arm": "single_read",
                           "status": "running", "query_shape": [case.R], "query_is_leaf": True,
                           "dispatch": "one unchanged public attnres call; no output assembly or query-bank select autograd",
                           "measured_queries": 1}
    try:
        expected = multiquery_oracle(inputs["values"], query.unsqueeze(0), eps=EPS, scale=1.0)[0]
        expected_grads = torch.autograd.grad(expected, inputs["leaves"], inputs["upstream"])
        actual = _call(function, inputs)
        actual_grads = torch.autograd.grad(actual, inputs["leaves"], inputs["upstream"])
        row["qualification"] = {"status": "passed", "tolerance": dict(TOLERANCE),
                                 "output": _errors(actual, expected),
                                 "gradients": [_errors(a, e) for a, e in zip(actual_grads, expected_grads)]}
        del actual, expected, actual_grads, expected_grads
        row["saved_auxiliary"] = _saved_auxiliary(function, inputs)
        row["timings"] = _measure_phases(function, inputs, warmup=warmup, samples=samples,
                                          launch_profile=launch_profile, resources=resources)
        row["status"] = "passed"
    except Exception as error:
        row["status"] = "failed"
        row["error"] = {"type": type(error).__name__, "message": str(error),
                        "traceback": traceback.format_exc()}
    return row


def summarize_cases(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries = {}
    for case_id in sorted({str(row["case_id"]) for row in rows}):
        group = [row for row in rows if row["case_id"] == case_id]
        candidates = [row for row in group if "fused_" in str(row["arm"])]
        passed = sum(row["status"] == "passed" for row in candidates)
        failed = any(row["status"] == "failed" for row in group)
        summaries[case_id] = {"status": "failed" if failed else "qualified" if passed else "unsupported",
                              "candidate_arms_passed": passed,
                              "candidate_arms_requested": len(candidates),
                              "unsupported_candidate_arms": sum(row["status"] == "unsupported_by_resource_policy"
                                                                for row in candidates)}
    return summaries


@aot_config.patch(donated_buffer=False)
def benchmark_case(case: Case, *, strategies: Sequence[str] = STRATEGIES,
                   compiled: bool = True, warmup: int = 5, samples: int = 15,
                   launch_profile: bool = True, resources: Path | None = None,
                   qualification_only: bool = False, check_graph: bool = False,
                   external_selected: str | None = None,
                   checkpoint: Callable[[list[dict[str, Any]]], None] | None = None,
                   seed: int = SEED) -> list[dict[str, Any]]:
    # Each shape has different compile-time loop bounds; campaign-wide Dynamo
    # guard limits must not turn later, independently valid cases into failures.
    if compiled:
        torch.compiler.reset()
    functions = _functions(case, strategies, compiled=compiled, external_selected=external_selected)
    rows: list[dict[str, Any]] = []
    if case.mode == "dense" and not qualification_only:
        rows.append(single_read_baseline(case, seed=seed, warmup=warmup, samples=samples,
                                         launch_profile=launch_profile, resources=resources))
        if checkpoint:
            checkpoint(rows)
    order = list(functions)
    random.Random(seed).shuffle(order)
    for name in order:
        inputs = _make_inputs(case, seed=seed)
        function = functions[name]
        row: dict[str, Any] = {"case": asdict(case), "case_id": case.id, "arm": name,
                               "status": "running", "logical_traffic": logical_traffic(case, name)}
        try:
            if "fused_" in name:
                if case.mode == "dense" and case.M == 1:
                    row["dispatch"] = "unchanged public single-query attnres; strategy is ignored for M=1"
                    row["logical_traffic"] = logical_traffic(case, "independent")
                else:
                    from attnres._kernels.multiquery import _policy
                    selected_strategy = name.rsplit("fused_", 1)[1]
                    try:
                        policy = _policy(case.D, case.R, case.M, selected_strategy)
                    except ValueError as error:
                        row.update(status="unsupported_by_resource_policy", reason=str(error))
                        rows.append(row)
                        if checkpoint:
                            checkpoint(rows)
                        del inputs
                        continue
                    row["launch_policy"] = policy
                    row["logical_traffic"] = logical_traffic(
                        case, f"fused_{policy['strategy']}", query_tile=policy["query_tile"],
                        value_tile=policy["value_tile"])
                    row["launcher_workspace"] = launcher_workspace(case, policy)
                    if case.mode == "selected":
                        row["public_adapter_overhead"] = "Includes asynchronous device-side ID bounds validation."
            row["qualification"] = qualify(case, function, inputs)
            if check_graph and name.startswith("compiled_fused"):
                row["cuda_graph"] = graph_replays(case, function, inputs)
                # Graph checks modify input data and selected IDs. Restore the
                # deterministic case before any measurements or zero-expert checks.
                inputs = _make_inputs(case, seed=seed)
            if not qualification_only:
                row["saved_auxiliary"] = _saved_auxiliary(function, inputs)
                row["timings"] = _measure_phases(function, inputs, warmup=warmup, samples=samples,
                                                  launch_profile=launch_profile, resources=resources)
            row["status"] = "passed"
        except Exception as error:
            row["status"] = "failed"
            row["error"] = {"type": type(error).__name__, "message": str(error),
                            "traceback": traceback.format_exc()}
        rows.append(row)
        if checkpoint:
            checkpoint(rows)
        del inputs
        gc.collect()
    reference_name = "independent" if case.mode == "dense" else "per_slot_reference"
    reference = next((r for r in rows if r["arm"] == reference_name and r["status"] == "passed"), None)
    if reference and "timings" in reference:
        for row in rows:
            if row["status"] == "passed" and "timings" in row:
                row["ratio_candidate_over_baseline"] = {
                    mode: row["timings"][mode]["median_ms"] / reference["timings"][mode]["median_ms"]
                    for mode in MODES}
                row["ratio_baseline"] = reference_name
                row["ratio_method"] = "ratio of medians; randomized arm order; no significance claim"
    single = next((r for r in rows if r["arm"] == "single_read" and r["status"] == "passed"), None)
    if single:
        for row in rows:
            if row["status"] == "passed" and "timings" in row and row["arm"] != "single_read":
                row["ratio_candidate_over_M_single"] = {
                    mode: row["timings"][mode]["median_ms"] / (case.M * single["timings"][mode]["median_ms"])
                    for mode in MODES}
                row["M_single_denominator_note"] = (
                    "M times the median of a separately measured one-query call with a [R] leaf; "
                    "excludes output assembly and query-bank-select backward. The independent arm "
                    "separately measures the assembled M-call operation.")
    return rows


def campaign(cases: Sequence[Case], *, output: Path | None = None,
             dry_run: bool = False, **kwargs: Any) -> dict[str, Any]:
    report: dict[str, Any] = {"schema_version": 1, "status": "planned",
        "environment": environment(), "cases": [asdict(case) for case in cases], "results": [],
        "measurement_contract": {
            "dtype": "bfloat16", "accumulation": "float32", "eps": EPS, "scale": 1.0,
            "seed": SEED, "timing": "CUDA events; warmed forward/backward; raw samples retained",
            "backward": "autograd.grad on a retained forward graph built outside timing",
            "compiled_donated_buffers": False,
            "compiled_buffer_policy": "AOT buffer donation is disabled for every arm inside benchmark_case so backward-only timing can safely reuse its graph; caller configuration is restored afterwards.",
            "baseline_dense": "M independent public attnres calls, including output assembly",
            "baseline_single": "Separate original attnres with [R] query leaf; report T_candidate/(M*T_single) for each phase",
            "baseline_selected": "K independent PyTorch gathers and per-token equations; not the old static-query kernel",
            "hardware_counters": "DRAM traffic and achieved occupancy require separate Nsight collection",
            "speed_claim": "No CUDA performance or correctness claim is made by a skipped/dry-run report."},
        "profiling_commands": {
            "nsys": "nsys profile --trace=cuda,nvtx -o multiquery python -m benchmarks.multiquery --profile smoke --max-cases 1",
            "ncu": "ncu --target-processes all --metrics dram__bytes_read.sum,dram__bytes_write.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block python -m benchmarks.multiquery --profile smoke --max-cases 1 --no-compile --no-launch-profile --warmup 1 --samples 1",
            "note": "Nsight metric availability depends on tool/device; use ncu --query-metrics. Profile separately from timings."}}
    if dry_run:
        report["status"] = "dry_run"
    elif not torch.cuda.is_available():
        report["status"] = "skipped"
        report["skip_reason"] = "CUDA is not available; no GPU kernels, correctness tests, or timings executed"
    else:
        report["status"] = "running"
        started = time.perf_counter()
        for index, case in enumerate(cases):
            committed = list(report["results"])
            def checkpoint(rows: list[dict[str, Any]], committed_rows=committed, case_index=index) -> None:
                report["results"] = [*committed_rows, *rows]
                report["completed_case_index"] = case_index
                if output:
                    atomic_json(output, report)
            rows = benchmark_case(case, seed=SEED + index, checkpoint=checkpoint, **kwargs)
            report["results"] = [*committed, *rows]
            if output:
                atomic_json(output, report)
        report["wall_seconds"] = time.perf_counter() - started
        report["case_summary"] = summarize_cases(report["results"])
        report["status"] = ("failed" if any(r["status"] == "failed" for r in report["results"])
                            else "incomplete" if any(r["status"] == "unsupported" for r in report["case_summary"].values())
                            else "passed")
    if output:
        atomic_json(output, report)
    return report


def parser(*, qualification: bool = False) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--profile", choices=("smoke", "full", "cartesian", "correctness"),
                        default="correctness" if qualification else "smoke")
    result.add_argument("--rows", type=int, default=32 if qualification else 256)
    result.add_argument("--output", type=Path, default=Path("results/multiquery_qualification.json"
                                                           if qualification else "results/multiquery_benchmark.json"))
    result.add_argument("--case", help="exact case id or substring")
    result.add_argument("--cases-json", type=Path, help="explicit list of Case field mappings")
    result.add_argument("--max-cases", type=int)
    result.add_argument("--strategies", default=",".join(STRATEGIES))
    result.add_argument("--warmup", type=int, default=5)
    result.add_argument("--samples", type=int, default=15)
    result.add_argument("--no-compile", action="store_true")
    result.add_argument("--no-launch-profile", action="store_true")
    result.add_argument("--resources", type=Path)
    result.add_argument("--external-selected", help="Experiment-2 adapter as module:callable")
    result.add_argument("--qualification-only", action="store_true", default=qualification)
    result.add_argument("--check-cuda-graph", action="store_true", default=qualification)
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--require-cuda", action="store_true",
                        help="exit 2 rather than 0 when CUDA qualification is skipped")
    return result


def main(argv: Sequence[str] | None = None, *, qualification: bool = False) -> int:
    arguments = parser(qualification=qualification).parse_args(argv)
    strategies = tuple(s.strip() for s in arguments.strategies.split(",") if s.strip())
    if not strategies or any(strategy not in STRATEGIES for strategy in strategies):
        raise ValueError(f"strategies must be a nonempty subset of {STRATEGIES}")
    if arguments.samples < 1 or arguments.warmup < 0:
        raise ValueError("samples must be positive, warmup nonnegative")
    if arguments.max_cases is not None and arguments.max_cases < 1:
        raise ValueError("max-cases must be positive")
    cases = load_cases(arguments.cases_json) if arguments.cases_json else matrix(arguments.profile, rows=arguments.rows)
    if arguments.case:
        cases = [case for case in cases if arguments.case in case.id]
    if arguments.max_cases is not None:
        cases = cases[:arguments.max_cases]
    if not cases:
        raise ValueError("case selection matched no cases")
    report = campaign(cases, output=arguments.output, dry_run=arguments.dry_run,
                      strategies=strategies, compiled=not arguments.no_compile,
                      warmup=arguments.warmup, samples=arguments.samples,
                      launch_profile=not arguments.no_launch_profile, resources=arguments.resources,
                      qualification_only=arguments.qualification_only,
                      check_graph=arguments.check_cuda_graph,
                      external_selected=arguments.external_selected)
    print(json.dumps({"status": report["status"], "cases": len(cases),
                      "completed_arms": len(report["results"]), "output": str(arguments.output),
                      "skip_reason": report.get("skip_reason")}, sort_keys=True))
    if report["status"] in {"failed", "incomplete"}:
        return 1
    if report["status"] == "skipped" and arguments.require_cuda:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
