#!/usr/bin/env python3
"""Compile exact multi-query launch plans for SM90 without a CUDA device.

Fake tensors exercise the production Python launchers while JIT launch hooks
compile their observed signatures/constexprs with an explicit CUDA target.
No CUDA driver is initialized and no kernel is executed.  All compiler IR,
PTX, cubins, PTXAS diagnostics, and resource estimates are preserved.

Example:
  python scripts/compile_multiquery_sm90.py --profile smoke --max-cases 4 \
      --output results/multiquery_sm90
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import re
import shlex
import subprocess
import sys
import traceback
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.multiquery import Case, atomic_json, environment, load_cases, matrix


SM90_LIMITS = {
    "registers_per_sm": 65536,
    "shared_bytes_per_sm": 228 * 1024,
    "max_threads_per_sm": 2048,
    "max_warps_per_sm": 64,
    "max_ctas_per_sm": 32,
    "warp_size": 32,
    "register_allocation_granularity_per_warp": 256,
    "shared_allocation_granularity": 256,
}


def parse_ptxas_resources(text: str) -> dict[str, int | None]:
    """PTXAS diagnostics, including spills introduced after PTX emission."""
    expressions = {
        "registers_per_thread": r"Used\s+(\d+)\s+registers",
        "stack_frame_bytes": r"(\d+)\s+bytes stack frame",
        "spill_store_bytes": r"(\d+)\s+bytes spill stores",
        "spill_load_bytes": r"(\d+)\s+bytes spill loads",
        "static_shared_bytes": r"(\d+)\s+bytes smem",
    }
    result = {}
    for name, expression in expressions.items():
        match = re.search(expression, text)
        result[name] = int(match.group(1)) if match else None
    return result


def occupancy_estimate(*, registers: int | None, shared_bytes: int,
                       num_warps: int, num_ctas: int = 1) -> dict[str, Any]:
    """Architectural upper bound, not measured/achieved occupancy.

    Register and shared-memory allocations are rounded conservatively to
    allocation units.  The estimate omits register partitions, barriers,
    cluster placement, runtime carveouts, and scheduling/latency effects.
    """
    result: dict[str, Any] = {
        "kind": "SM90 architectural CTA residency upper bound; not measured occupancy",
        "assumed_limits": dict(SM90_LIMITS), "num_warps": num_warps,
        "num_ctas_per_cluster": num_ctas,
        "measured_occupancy": None,
        "limitations": ["Assumes full 228 KiB shared-memory carveout is available.",
                        "Ignores register partitions, barriers, and cluster scheduling constraints.",
                        "Does not predict achieved occupancy or kernel speed."],
    }
    if registers is None or registers < 1 or num_warps < 1 or shared_bytes < 0:
        result.update(status="unavailable", reason="missing or invalid compiler resources")
        return result
    if num_ctas != 1:
        result.update(status="unavailable", reason="clustered launches require a cluster occupancy model")
        return result
    warp_size = SM90_LIMITS["warp_size"]
    registers_per_warp = math.ceil(registers * warp_size / 256) * 256
    registers_per_cta = registers_per_warp * num_warps
    shared_per_cta = math.ceil(shared_bytes / 256) * 256
    bounds = {
        "registers": SM90_LIMITS["registers_per_sm"] // registers_per_cta,
        "shared_memory": (SM90_LIMITS["shared_bytes_per_sm"] // shared_per_cta
                          if shared_per_cta else SM90_LIMITS["max_ctas_per_sm"]),
        "threads": SM90_LIMITS["max_threads_per_sm"] // (num_warps * warp_size),
        "warps": SM90_LIMITS["max_warps_per_sm"] // num_warps,
        "cta_limit": SM90_LIMITS["max_ctas_per_sm"],
    }
    ctas = min(bounds.values())
    result.update(status="estimated", rounded_registers_per_cta=registers_per_cta,
                  rounded_shared_bytes_per_cta=shared_per_cta, cta_bounds=bounds,
                  limiting_resources=[name for name, bound in bounds.items() if bound == ctas],
                  resident_ctas_per_sm_upper_bound=ctas,
                  resident_warps_per_sm_upper_bound=ctas * num_warps,
                  active_warp_fraction_upper_bound=ctas * num_warps / SM90_LIMITS["max_warps_per_sm"])
    return result


def _signature(value: Any) -> Any:
    import torch
    if isinstance(value, torch.Tensor):
        names = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32",
                 torch.float64: "fp64", torch.int8: "i8", torch.int16: "i16",
                 torch.int32: "i32", torch.int64: "i64", torch.uint8: "u8", torch.bool: "i1"}
        if value.dtype not in names:
            raise TypeError(f"unsupported offline tensor dtype {value.dtype}")
        return "*" + names[value.dtype]
    if isinstance(value, (tuple, list)):
        return tuple(_signature(item) for item in value)
    if isinstance(value, bool):
        return "i1"
    if isinstance(value, int):
        return "i32" if -(1 << 31) <= value < (1 << 31) else "i64"
    if isinstance(value, float):
        return "fp32"
    if value is None:
        return "constexpr"
    raise TypeError(f"cannot form offline signature for {type(value).__name__}")


def _serial_constant(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_serial_constant(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _tensor_arguments(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    import torch
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield from _tensor_arguments(item, f"{prefix}.{name}" if prefix else str(name))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _tensor_arguments(item, f"{prefix}[{index}]")


def _fake_storage_key(tensor: Any) -> int:
    # Fake storage identity groups views without inspecting a data pointer or
    # initializing CUDA.  This identity is local evidence, never an ABI address.
    return tensor.untyped_storage()._cdata


class OfflineCompiler:
    def __init__(self, output: Path, *, arch: int = 90):
        self.output = output
        self.arch = arch
        self.rows: list[dict[str, Any]] = []
        self.buffers: dict[int, dict[str, Any]] = {}
        self.compiled: dict[str, dict[str, Any]] = {}
        self.phase = "forward"

    def record(self, jit: Any, name: str, args: Sequence[Any], kwargs: Mapping[str, Any]) -> Any:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        arguments = dict(zip(jit.arg_names, args))
        arguments.update({key: value for key, value in kwargs.items() if key in jit.arg_names})
        signature = inspect.signature(jit.fn)
        for parameter in signature.parameters.values():
            if parameter.name not in arguments and parameter.default is not inspect.Parameter.empty:
                arguments[parameter.name] = parameter.default
        missing = set(jit.arg_names) - set(arguments)
        if missing:
            raise ValueError(f"launch omitted required arguments for {name}: {sorted(missing)}")
        constants = {}
        types = {}
        constexpr_indices = set(jit.constexprs)
        for index, argument_name in enumerate(jit.arg_names):
            value = arguments[argument_name]
            if index in constexpr_indices or value is None:
                constants[argument_name] = value
                types[argument_name] = "constexpr"
            else:
                types[argument_name] = _signature(value)
        options = {key: kwargs[key] for key in ("num_warps", "num_stages", "num_ctas",
                  "enable_fp_fusion", "maxnreg") if key in kwargs}
        options.setdefault("num_warps", 4)
        descriptor = {"name": name, "signature": types,
                      "constants": {key: _serial_constant(value) for key, value in constants.items()},
                      "options": options, "arch": self.arch}
        digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
        grid = kwargs.get("grid")
        if callable(grid):
            grid = grid(arguments)
        for argument_name, tensor in _tensor_arguments(arguments):
            storage = _fake_storage_key(tensor)
            self.buffers.setdefault(storage, {
                "shape": list(tensor.shape), "stride": list(tensor.stride()),
                "dtype": str(tensor.dtype), "storage_bytes": int(tensor.untyped_storage().nbytes()),
                "first_kernel": name, "first_phase": self.phase,
                "argument": argument_name})
        if digest not in self.compiled:
            folder = self.output / "kernels" / digest
            folder.mkdir(parents=True, exist_ok=True)
            source = ASTSource(fn=jit, signature=types, constexprs=constants)
            kernel = triton.compile(source, target=GPUTarget("cuda", self.arch, 32), options=options)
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
            shared = int(getattr(metadata, "shared", 0))
            resources = self._ptxas(folder, kernel.asm["ptx"], options)
            row = {**descriptor, "status": "compiled", "hash": kernel.hash,
                   "compiled_name": kernel.name, "files": files,
                   "compiler_shared_memory_per_cta_bytes": shared,
                   "ptxas_resources": resources,
                   "occupancy_estimate": occupancy_estimate(
                       registers=resources.get("registers_per_thread"), shared_bytes=shared,
                       num_warps=int(options["num_warps"]), num_ctas=int(options.get("num_ctas", 1))),
                   "alignment_specialization": "No runtime pointer/divisibility attributes assumed; generic pointers.",
                   "ir_inspection": {
                       "ttgir_layouts": [line for line in kernel.asm.get("ttgir", "").splitlines()
                                         if re.match(r"^#\w+\s*=\s*#ttg\.", line)],
                       "ttgir_load_operations": [line.strip() for line in kernel.asm.get("ttgir", "").splitlines()
                                                 if "tt.load " in line],
                       "ttgir_layout_conversions": [line.strip() for line in kernel.asm.get("ttgir", "").splitlines()
                                                    if "ttg.convert_layout " in line],
                       "ptx_static_global_load_instructions": len(re.findall(r"\bld\.global(?:\.|\b)", kernel.asm["ptx"])),
                       "note": "Static compiler IR only. Layout conversions may duplicate loads; these counts are not executed instructions or memory bytes."},
                   "cuda_executed": False}
            self.compiled[digest] = row
            atomic_json(folder / "metadata.json", row)
        row = {**self.compiled[digest], "phase": self.phase,
               "launch_grid": list(grid) if isinstance(grid, (list, tuple)) else grid,
               "launch_sequence": len(self.rows)}
        self.rows.append(row)
        return None

    def _ptxas(self, folder: Path, ptx: str, options: Mapping[str, Any]) -> dict[str, Any]:
        from triton.backends.nvidia.compiler import get_ptxas
        tool = get_ptxas(self.arch) if "arch" in inspect.signature(get_ptxas).parameters else get_ptxas()
        path = getattr(tool, "path", tool[0] if isinstance(tool, tuple) else str(tool))
        target_match = re.search(r"\.target\s+(sm_\w+)", ptx)
        target = target_match.group(1) if target_match else f"sm_{self.arch}"
        command = [str(path), "-lineinfo", "-v", f"--gpu-name={target}",
                   str(folder / "kernel.ptx"), "-o", str(folder / "resource_check.cubin")]
        if options.get("enable_fp_fusion") is False:
            command.insert(1, "--fmad=false")
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        diagnostics = result.stdout + result.stderr
        (folder / "ptxas.log").write_text(diagnostics, encoding="utf-8")
        (folder / "ptxas_command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"PTXAS resource reassembly failed: {diagnostics}")
        return {**parse_ptxas_resources(diagnostics), "status": "assembled",
                "log": str(folder / "ptxas.log"), "command": command,
                "note": "Verbose PTXAS reassembly of the preserved PTX; spill counts are bytes, not instructions."}


@contextlib.contextmanager
def capture_launches(compiler: OfflineCompiler) -> Iterator[None]:
    hooks, seen = [], set()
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
                def record(*args: Any, _jit=candidate, _name=f"{module_name}.{name}", **kwargs: Any) -> Any:
                    return compiler.record(_jit, _name, args, kwargs)
                candidate.run = record
        yield
    finally:
        for candidate, original in hooks:
            candidate.run = original


def compile_case(case: Case, strategy: str, compiler: OfflineCompiler, *, phase: str = "both") -> dict[str, Any]:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from attnres._kernels import multiquery

    before = len(compiler.rows)
    compiler.buffers = {}
    result: dict[str, Any] = {"case_id": case.id, "case": case.__dict__, "strategy": strategy,
                              "cuda_executed": False,
                              "execution_scope": ("Private M=1 candidate diagnostic; public dense M=1 delegates to unchanged attnres for every strategy."
                                                  if case.mode == "dense" and case.M == 1 else
                                                  "Production low-level launchers; public adapter validation and autograd overhead are outside this capture."),
                              "excluded_from_triton_launch_count": ("ATen stable sort and public asynchronous ID bounds validation; neither is compiled/executed by this offline pass."
                                                                    if case.mode == "selected" else
                                                                    "ATen tensor preparation/copies and public adapter overhead.")}
    try:
        result["launch_policy"] = multiquery._policy(case.D, case.R, case.M, strategy)
    except ValueError as error:
        result.update(status="unsupported_by_resource_policy", reason=str(error))
        return result
    with FakeTensorMode():
        def empty(shape: tuple[int, ...], *, dtype: Any = torch.bfloat16,
                  strided: bool = False) -> Any:
            # CPU fake storage avoids CUDA device guards in CPU-only PyTorch
            # builds.  The launchers are device-independent; dtype, shape,
            # strides, arguments and explicit SM90 compilation are identical.
            tensor = torch.empty((*shape[:-1], shape[-1] * 2) if strided else shape,
                                 device="cpu", dtype=dtype)
            return tensor[..., ::2] if strided else tensor
        if case.container == "packed":
            sources = [empty((case.S, case.N, case.D), strided=case.strided)]
        else:
            sources = [empty((case.N, case.D), strided=case.strided) for _ in range(case.S)]
            if case.repeated_sources and case.S > 1:
                sources[-1] = sources[0]
        queries = empty((case.M if case.mode == "dense" else case.E, case.R), strided=case.strided)
        ids = empty((case.N, case.M), dtype=torch.int64) if case.mode == "selected" else None
        input_storages = {_fake_storage_key(t) for _, t in _tensor_arguments([sources, queries, ids])}
        compiler.phase = "forward"
        output_layout = "token_major" if case.mode == "selected" else case.output_layout
        with capture_launches(compiler):
            output, saved, inv, logits, stats = multiquery.forward(
                sources, queries, ids, case.container == "packed", 2**-23, 1.0,
                strategy, output_layout)
            output_storages = {_fake_storage_key(output)}
            forward_saved = {_fake_storage_key(t) for t in (saved, inv, logits, stats)}
            if phase in {"both", "backward"}:
                compiler.phase = "backward"
                grad_output = torch.empty_like(output)
                input_storages.add(_fake_storage_key(grad_output))
                gradients = multiquery.backward(
                    sources, queries, ids, case.container == "packed", saved, grad_output,
                    inv, logits, stats, 1.0, output_layout)
                output_storages.update(_fake_storage_key(t) for _, t in _tensor_arguments(gradients))
            workspaces = [{**buffer, "saved_for_backward": key in forward_saved}
                          for key, buffer in compiler.buffers.items()
                          if key not in input_storages and key not in output_storages]
    rows = compiler.rows[before:]
    if phase == "backward":
        rows = [row for row in rows if row["phase"] == "backward"]
    result.update(status="compiled", kernel_launches=len(rows), launches=rows,
                  explicit_workspace_buffers=workspaces,
                  explicit_workspace_unique_storage_bytes=sum(buffer["storage_bytes"] for buffer in workspaces),
                  workspace_note="Sum of unique launcher buffers observed as kernel arguments, excluding inputs/public outputs/returned gradients; not peak live memory. Includes saved-for-backward arrays.")
    return result


def source_hashes(*, snapshot: Path | None = None) -> dict[str, dict[str, Any]]:
    """Freeze all package Python sources used by the low-level launchers."""
    result = {}
    files = [*sorted((ROOT / "src" / "attnres").rglob("*.py")),
             ROOT / "scripts" / "compile_multiquery_sm90.py"]
    for path in files:
        relative = path.relative_to(ROOT)
        content = path.read_bytes()
        result[str(relative)] = {"sha256": hashlib.sha256(content).hexdigest(),
                                 "bytes": len(content)}
        if snapshot is not None:
            destination = snapshot / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full", "cartesian", "correctness"), default="smoke")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--case")
    parser.add_argument("--cases-json", type=Path)
    parser.add_argument("--strategies", default="online,tiled,routing")
    parser.add_argument("--phase", choices=("forward", "backward", "both"), default="both")
    parser.add_argument("--output", type=Path, default=Path("results/multiquery_sm90"))
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)
    strategies = tuple(s.strip() for s in arguments.strategies.split(",") if s.strip())
    if not strategies or any(s not in {"auto", "online", "tiled", "routing"} for s in strategies):
        raise ValueError("invalid strategy selection")
    if arguments.max_cases is not None and arguments.max_cases < 1:
        raise ValueError("max-cases must be positive")
    cases = load_cases(arguments.cases_json) if arguments.cases_json else matrix(arguments.profile, rows=arguments.rows)
    if arguments.case:
        cases = [case for case in cases if arguments.case in case.id]
    if arguments.max_cases is not None:
        cases = cases[:arguments.max_cases]
    if not cases:
        raise ValueError("case selection matched no cases")
    report: dict[str, Any] = {"schema_version": 1, "target": "sm90", "status": "dry_run" if arguments.dry_run else "running",
        "environment": environment(), "cuda_executed": False, "results": [],
        "evidence_scope": "Offline compiler output and conservative resource estimates only; CUDA correctness/performance pending.",
        "planned_cases": [case.__dict__ for case in cases], "strategies": strategies,
        "phase": arguments.phase}
    arguments.output.mkdir(parents=True, exist_ok=True)
    report["source_files_initial"] = source_hashes(snapshot=arguments.output / "source_snapshot")
    compiler = OfflineCompiler(arguments.output)
    if not arguments.dry_run:
        for case in cases:
            for strategy in strategies:
                try:
                    row = compile_case(case, strategy, compiler, phase=arguments.phase)
                except Exception as error:
                    row = {"case_id": case.id, "strategy": strategy, "status": "failed",
                           "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
                           "cuda_executed": False}
                report["results"].append(row)
                atomic_json(arguments.output / "report.json", report)
                print(json.dumps({"case_id": case.id, "strategy": strategy,
                                  "status": row["status"], "kernel_launches": row.get("kernel_launches"),
                                  "error": row.get("error")}), flush=True)
        report["status"] = "failed" if any(row["status"] == "failed" for row in report["results"]) else "compiled"
    report["source_files_final"] = source_hashes()
    report["sources_changed_during_compilation"] = report["source_files_initial"] != report["source_files_final"]
    if report["sources_changed_during_compilation"] and not arguments.dry_run:
        report["status"] = "source_changed"
    atomic_json(arguments.output / "report.json", report)
    print(json.dumps({"status": report["status"], "report": str(arguments.output / "report.json"),
                      "unique_compilations": len(compiler.compiled)}))
    return 1 if report["status"] in {"failed", "source_changed"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
