"""Run the actual multiquery Triton kernels through their CPU interpreter.

This is an arithmetic/layout surrogate, not CUDA qualification.  The default
FP32 suite executes the real low-level kernels and compares with independent
equations and closed-form derivatives.  BF16 cases additionally exercise raw
storage and are labelled separately because Triton's interpreter can use a
different FP32-to-BF16 rounding rule from native CUDA and PyTorch.

The custom-op checks register CPU implementations ONLY in this disposable
validation process.  Those implementations call the same low-level Triton
kernels.  AOT/fullgraph tests execute real forward and backward interpreter
bodies, while the unchanged public APIs continue to reject CPU inputs.

Reproduce from the repository root:

    TRITON_INTERPRET=1 python scripts/interpret_multiquery.py --output results.json
    TRITON_INTERPRET=1 python scripts/interpret_multiquery.py --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

# This must precede any import of Triton or modules decorated with triton.jit.
if os.environ.get("TRITON_INTERPRET", "1") != "1":
    raise RuntimeError("this validation process requires TRITON_INTERPRET=1")
os.environ["TRITON_INTERPRET"] = "1"
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))

import torch
import triton
import triton.language as tl

from attnres._kernels import multiquery as kernels
from validation.multiquery_oracle import (
    multiquery_backward,
    multiquery_oracle,
    selected_backward,
    selected_oracle,
)
from validation.source_checks import _NoSourceStack


@triton.jit
def _storage_conversion_probe(source, output, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    value = tl.load(source + offsets, offsets < COUNT, other=0)
    tl.store(output + offsets, value, offsets < COUNT)


def _truncate_bf16(value):
    return (value.contiguous().float().view(torch.int32) >> 16).to(torch.int16).view(torch.bfloat16)


def bf16_conversion_probe():
    import triton.runtime.interpreter as interpreter

    source = torch.tensor([1.00390625, 1.005859375, 1.01171875, -1.005859375,
                           1.998046875, 0.], dtype=torch.float32)
    output = torch.empty_like(source, dtype=torch.bfloat16)
    _storage_conversion_probe[(1,)](source, output, COUNT=source.numel(), BLOCK=8)
    native = source.to(torch.bfloat16)
    truncated = _truncate_bf16(source)
    matches_native = torch.equal(output, native)
    matches_truncated = torch.equal(output, truncated)
    if not (matches_native or matches_truncated):
        raise AssertionError("BF16 interpreter conversion matched neither probed reference rule")
    interpreter_path = Path(inspect.getfile(interpreter))
    return {
        "input_fp32": source.tolist(),
        "interpreter_bf16_as_float": output.float().tolist(),
        "pytorch_rne_bf16_as_float": native.float().tolist(),
        "truncate_bf16_as_float": truncated.float().tolist(),
        "matches_pytorch_round_to_nearest_even": matches_native,
        "matches_fp32_high_16_bits": matches_truncated,
        "observed_rule": "round_to_nearest_even" if matches_native else "truncate_mantissa",
        "interpreter_source": str(interpreter_path),
        "interpreter_source_sha256": hashlib.sha256(interpreter_path.read_bytes()).hexdigest(),
        "meaning": "Evidence about this CPU interpreter only; native CUDA BF16 remains unqualified.",
    }


def _case(mode, sources, count, width, rank, *, strategy="auto", container="packed",
          leading=(2,), layout=None, strided=True, dtype="float32", scale=.7):
    return dict(mode=mode, sources=sources, count=count, width=width, rank=rank,
                strategy=strategy, container=container, leading=list(leading),
                layout=layout or ("token_major" if mode == "selected" else "query_major"),
                strided=strided, dtype=dtype, scale=scale, eps=.01, experts=23)


def build_cases(smoke=False):
    if smoke:
        return [
            _case("dense", 3, 2, 17, 5, strategy="online", container="list", leading=(2, 3)),
            _case("dense", 3, 4, 33, 32, strategy="tiled", layout="token_major"),
            _case("dense", 3, 8, 1024, 64, strategy="routing", leading=(1,)),
            _case("dense", 1, 3, 17, 17, container="tuple", leading=()),
            _case("selected", 3, 2, 17, 5, strategy="routing", container="list", leading=(2, 3)),
            _case("selected", 3, 1, 17, 17, strategy="online"),
            _case("selected", 3, 2, 17, 5, strategy="tiled", dtype="bfloat16"),
        ]
    cases = []
    for count in (1, 2, 3, 4, 6, 8, 16):
        for strategy in ("auto", "online", "tiled", "routing"):
            cases.append(_case("dense", 5, count, 19, 7, strategy=strategy,
                               container="packed" if count % 2 else "list", leading=(2, 3),
                               layout="token_major" if count % 2 else "query_major"))
            cases.append(_case("selected", 5, count, 17, 5, strategy=strategy,
                               container="tuple" if count % 2 else "packed", leading=(2, 3)))
        cases.append(_case("dense", 3, count, 17, 17, container="tuple", leading=(2, 3)))
    cases.extend([
        _case("dense", 1, 4, 17, 3, container="list"),
        _case("selected", 1, 2, 17, 3, container="tuple"),
        _case("dense", 3, 4, 33, 32, strategy="online", scale=-.7),
        _case("dense", 3, 6, 33, 32, strategy="tiled", container="list"),
        _case("selected", 3, 2, 33, 32, strategy="routing", scale=-.7),
        _case("dense", 7, 4, 17, 1, strategy="online", container="list", scale=0.),
        _case("selected", 7, 2, 17, 1, strategy="online", container="list", scale=0.),
        _case("dense", 3, 3, 17, 5, container="tuple", leading=()),
        _case("selected", 3, 2, 17, 5, container="tuple", leading=()),
    ])
    # Realistic S/D/R coverage, with bounded token counts for a CPU interpreter.
    for source_count, width, rank, count in (
        (25, 512, 16, 2), (37, 768, 32, 3), (49, 1024, 64, 4),
        (73, 2048, 128, 6), (129, 4096, 64, 8),
    ):
        cases.append(_case("dense", source_count, count, width, rank, leading=(1,)))
        cases.append(_case("selected", source_count, 2, width, rank, leading=(1,), container="list"))
    for mode, count, width, rank in (
        ("dense", 8, 1024, 1024), ("dense", 16, 768, 128),
        ("dense", 8, 4096, 4096), ("dense", 16, 4096, 128),
        ("selected", 8, 1024, 1024), ("selected", 16, 768, 128),
        ("selected", 8, 4096, 4096), ("selected", 2, 4096, 4096),
    ):
        cases.append(_case(mode, 3, count, width, rank, leading=(1,), strategy="routing"))
    for mode, count, strategy, container, width, rank in (
        ("dense", 2, "online", "list", 17, 5),
        ("dense", 4, "routing", "packed", 17, 17),
        ("dense", 8, "tiled", "tuple", 33, 32),
        ("dense", 8, "routing", "packed", 768, 128),
        ("selected", 1, "online", "list", 17, 5),
        ("selected", 2, "tiled", "packed", 17, 17),
        ("selected", 4, "routing", "tuple", 33, 32),
        ("selected", 8, "routing", "packed", 768, 128),
    ):
        cases.append(_case(mode, 5, count, width, rank, strategy=strategy, container=container,
                           dtype="bfloat16", leading=(2,)))
    return cases


def _randn(shape, dtype):
    return torch.randn(shape, dtype=torch.float32).to(dtype)


def _direct_inputs(case):
    dtype = getattr(torch, case["dtype"])
    s, d, r, count = (case[key] for key in ("sources", "width", "rank", "count"))
    leading = tuple(case["leading"])
    if case["container"] == "packed":
        if len(leading) == 2 and case["strided"]:
            values = _randn((s, leading[1], leading[0], d * 2), dtype).transpose(1, 2)[..., ::2]
        else:
            values = _randn((s, *leading, d * 2), dtype)[..., ::2]
        sources, packed = [values], True
    else:
        sources = []
        for index in range(s):
            if index % 3 == 1 and len(leading) == 2:
                source = _randn((leading[1], leading[0], d), dtype).transpose(0, 1)
            elif index % 3 == 1 and len(leading) == 1:
                source = _randn((d, leading[0]), dtype).T
            elif index % 3 == 2:
                source = _randn((*leading, d + 3), dtype)[..., :d]
            else:
                source = _randn((*leading, 2 * d), dtype)[..., ::2]
            sources.append(source)
        if s >= 4:
            sources[-1] = sources[0]
        packed = False
        values = tuple(sources) if case["container"] == "tuple" else sources
    qcount = case["experts"] if case["mode"] == "selected" else count
    queries = (_randn((r * 2, qcount), dtype) * .2).T[:, ::2]
    if case["mode"] == "selected":
        ids = torch.empty((*leading, count * 2), dtype=torch.int64)
        chosen = torch.tensor([0, 3, 7])[torch.arange(ids[..., ::2].numel()) % 3]
        selected = chosen.reshape(*leading, count)
        selected.reshape(-1, count)[0, :] = 0
        ids[..., ::2] = selected
        ids[..., 1::2] = 99  # Unselected padding is never a bank index.
        ids = ids[..., ::2]
    else:
        ids = None
    return values, sources, queries, ids, packed


def _metrics(actual, expected):
    a, e = actual.detach().float(), expected.detach().float()
    difference = a - e
    return {"max_abs": float(difference.abs().max()),
            "relative_l2": float(difference.norm() / e.norm().clamp_min(1e-12)),
            "expected_l2": float(e.norm()), "error_l2": float(difference.norm()),
            "finite": bool(torch.isfinite(a).all() and torch.isfinite(e).all())}


def _compare(actual, expected, *, atol, rtol):
    result = _metrics(actual, expected)
    if not result["finite"]:
        raise AssertionError("nonfinite interpreter output or analytic reference")
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)
    return result


def _f32_values(values):
    if isinstance(values, torch.Tensor):
        return values.float()
    return type(values)(value.float() for value in values)


def direct_case(case, seed, rounding_rule):
    torch.manual_seed(seed)
    values, sources, queries, ids, packed = _direct_inputs(case)
    shapes = {tuple(value.shape) for value in sources} if not packed else set()
    with _NoSourceStack(shapes, {len(sources)}):
        aux = kernels.forward(sources, queries, ids, packed, case["eps"], case["scale"],
                              case["strategy"], case["layout"])
    output = aux[0]
    upstream = _randn(tuple(reversed(output.shape)), output.dtype).permute(
        *reversed(range(output.ndim))
    )
    with _NoSourceStack(shapes, {len(sources)}):
        gradients = kernels.backward(sources, queries, ids, packed, aux[1], upstream,
                                     aux[2], aux[3], aux[4], case["scale"], case["layout"])
    kwargs = {"eps": case["eps"], "scale": case["scale"]}
    if ids is None:
        kwargs["output_layout"] = case["layout"]
        expected = multiquery_oracle(values, queries, **kwargs)
        ds, dq = multiquery_backward(values, queries, upstream, **kwargs)
    else:
        expected = selected_oracle(values, queries, ids, **kwargs)
        ds, dq = selected_backward(values, queries, ids, upstream, **kwargs)
    reference_gradients = [ds] if packed else list(ds)
    reference_gradients.append(dq)
    bf16 = output.dtype == torch.bfloat16
    atol, rtol = ((.05, .05) if bf16 else
                  ((2e-4, 2e-4) if case["width"] >= 768 else (3e-5, 1e-4)))
    metrics = {
        "output": _compare(output, expected, atol=atol, rtol=rtol),
        "gradient_edges": [_compare(a, e, atol=atol, rtol=rtol)
                           for a, e in zip(gradients, reference_gradients)],
        "tolerance": {"atol": atol, "rtol": rtol},
        "source_stack_guard": True,
        "max_probability_from_saved_logits_fp64": float(aux[3].double().softmax(0).max()),
        "forward_policy": kernels._policy(case["width"], case["rank"], case["count"],
                                          case["strategy"]),
    }
    assert len(gradients) == len(reference_gradients)
    if ids is not None:
        unused = [expert for expert in range(queries.shape[0]) if not bool((ids == expert).any())]
        assert torch.equal(gradients[-1][unused], torch.zeros_like(gradients[-1][unused]))
        metrics["unused_bank_rows_exactly_zero"] = len(unused)
    if bf16:
        # Compare to a reference with the observed interpreter storage rule as
        # well as the production-intended BF16/RNE reference above.
        fv, fq, fg = _f32_values(values), queries.float(), upstream.float()
        if ids is None:
            foutput = multiquery_oracle(fv, fq, **kwargs)
            fds, fdq = multiquery_backward(fv, fq, fg, **kwargs)
        else:
            foutput = selected_oracle(fv, fq, ids, **kwargs)
            fds, fdq = selected_backward(fv, fq, ids, fg, **kwargs)
        fgradients = ([fds] if packed else list(fds)) + [fdq]
        quantize = (_truncate_bf16 if rounding_rule == "truncate_mantissa" else
                    lambda tensor: tensor.to(torch.bfloat16))
        metrics["observed_storage_rule_reference"] = {
            "rule": rounding_rule,
            "output": _compare(output, quantize(foutput), atol=5e-4, rtol=.016),
            "gradient_edges": [_compare(a, quantize(e), atol=5e-4, rtol=.016)
                               for a, e in zip(gradients, fgradients)],
        }
    return metrics


def register_validation_cpu_kernels():
    """Process-local test overlay; never a production CPU fallback."""
    from attnres._kernels import multiquery_ops

    calls = {"forward": 0, "backward": 0}

    @multiquery_ops.multiquery_with_aux.register_kernel("cpu")
    def forward_cpu(sources, queries, selected_ids, packed, eps, scale, strategy, output_layout):
        calls["forward"] += 1
        shapes = {tuple(value.shape) for value in sources} if not packed else set()
        with _NoSourceStack(shapes, {len(sources)}):
            return tuple(kernels.forward(sources, queries, selected_ids, packed, eps, scale,
                                         strategy, output_layout))

    @multiquery_ops.multiquery_backward.register_kernel("cpu")
    def backward_cpu(sources, queries, selected_ids, packed, saved_output_fp32, grad_output,
                     saved_key_inv_rms, saved_logit, softmax_stats, scale, output_layout):
        calls["backward"] += 1
        shapes = {tuple(value.shape) for value in sources} if not packed else set()
        with _NoSourceStack(shapes, {len(sources)}):
            return kernels.backward(sources, queries, selected_ids, packed, saved_output_fp32,
                                    grad_output, saved_key_inv_rms, saved_logit, softmax_stats,
                                    scale, output_layout)

    return multiquery_ops, calls


def _custom_inputs(mode, dtype, seed):
    torch.manual_seed(seed)
    a = _randn((2, 3, 34), dtype).requires_grad_()
    b = _randn((3, 2, 17), dtype).requires_grad_()
    # A separate graph leaf aliases an entire source's storage without sharing
    # its autograd identity.  The first producer also occurs twice below.
    c = a[..., ::2].detach().requires_grad_()
    if mode == "selected":
        query = (_randn((10, 23), dtype) * .2).requires_grad_()
        ids = torch.tensor([[[0, 0], [3, 0], [3, 3]], [[7, 0], [0, 0], [0, 7]]])
        return (a, b, c, query, ids)
    q0 = (_randn((10,), dtype) * .2).requires_grad_()
    q1 = q0.detach().requires_grad_()
    return (a, b, c, q0, q1)


def _custom_views(args, mode, count):
    a, b, c, q0, q1 = args
    first = a[..., ::2]
    sources = [first, b.transpose(0, 1), first, c]
    if mode == "selected":
        return sources, q0.T[:, ::2], q1
    choices = (q0[::2], q1[::2], q0[::2], q0[::2])
    return sources, torch.stack(choices[:count]), None


def custom_op_case(mode, count, compiled, dtype, ops, calls):
    def operation(*args):
        sources, queries, ids = _custom_views(args, mode, count)
        return ops.multiquery_with_aux(sources, queries, ids, False, .01, .7,
                                      "auto", "token_major")[0]

    torch._dynamo.reset()
    operation_run = (torch.compile(operation, fullgraph=True, backend="aot_eager", dynamic=False)
                     if compiled else operation)
    before = calls.copy()
    replays = []
    for seed in (20261007, 20261008):
        args = _custom_inputs(mode, dtype, seed)
        output = operation_run(*args)
        parameters = args[:-1] if mode == "selected" else args
        upstream = torch.randn_like(output)
        gradients = torch.autograd.grad(output, parameters, upstream, retain_graph=True)
        sources, queries, ids = _custom_views(args, mode, count)
        expected = (selected_oracle(sources, queries, ids, eps=.01, scale=.7)
                    if mode == "selected" else
                    multiquery_oracle(sources, queries, eps=.01, scale=.7, output_layout="token_major"))
        expected_gradients = torch.autograd.grad(expected, parameters, upstream)
        tolerance = {"atol": .05, "rtol": .05} if dtype == torch.bfloat16 else {"atol": 3e-5, "rtol": 1e-4}
        replays.append({
            "seed": seed,
            "output": _compare(output, expected, **tolerance),
            "producer_gradients": [_compare(a, e, **tolerance)
                                   for a, e in zip(gradients, expected_gradients)],
        })
    execution_delta = {key: calls[key] - before[key] for key in calls}
    assert execution_delta["forward"] >= 2 and execution_delta["backward"] >= 2
    return {
        "mode": mode, "count": count, "dtype": str(dtype),
        "backend": "aot_eager/fullgraph" if compiled else "eager",
        "actual_interpreter_body_executions": execution_delta,
        "changed_input_runs": replays,
        "duplicate_source_producer": True,
        "distinct_storage_alias_source_edges": True,
        "duplicate_and_distinct_storage_alias_query_edges": mode == "dense",
    }


def _run_item(result, category, name, function, case=None):
    started = time.perf_counter()
    try:
        metrics = function()
        item = {"category": category, "name": name, "status": "passed", "metrics": metrics}
        result["passed"] += 1
    except Exception as error:
        item = {"category": category, "name": name, "status": "failed",
                "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        result["failed"] += 1
    item["elapsed_seconds"] = time.perf_counter() - started
    if case is not None:
        item["case"] = case
    result["cases"].append(item)
    print(f"{item['status']}: {category}/{name} ({item['elapsed_seconds']:.2f}s)", flush=True)
    if item["status"] == "failed":
        print(item["error"], flush=True)


def _source_hashes():
    paths = [
        "src/attnres/_kernels/multiquery.py",
        "src/attnres/_kernels/multiquery_ops.py",
        "validation/multiquery_oracle.py",
        "scripts/interpret_multiquery.py",
    ]
    return {relative: hashlib.sha256((_ROOT / relative).read_bytes()).hexdigest()
            for relative in paths}


def run(smoke=False, custom_ops=True):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    result = {
        "schema": 1,
        "scope": "Actual Triton CPU interpreter arithmetic/layout and private custom-op autograd surrogate",
        "not_qualified": ["native CUDA execution", "native BF16 rounding", "CUDA race freedom",
                          "CUDA fullgraph code generation", "H100 performance"],
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "torch": torch.__version__, "triton": triton.__version__,
                        "cuda_available": torch.cuda.is_available(),
                        "TRITON_INTERPRET": os.environ["TRITON_INTERPRET"]},
        "passed": 0, "failed": 0, "cases": [],
        "source_sha256_at_start": _source_hashes(),
    }
    result["bf16_conversion_probe"] = bf16_conversion_probe()
    rule = result["bf16_conversion_probe"]["observed_rule"]
    print(f"CPU interpreter mode; observed BF16 store rule: {rule}; CUDA qualification is pending.", flush=True)
    for index, case in enumerate(build_cases(smoke)):
        name = f"{index:03d}_{case['mode']}_S{case['sources']}_M{case['count']}_D{case['width']}_R{case['rank']}_{case['strategy']}_{case['dtype']}"
        _run_item(result, "lowlevel", name,
                  lambda c=case, i=index: direct_case(c, 20261007 + i, rule), case)
    if custom_ops:
        ops, calls = register_validation_cpu_kernels()
        cases = [("dense", 2, False, torch.float32), ("dense", 4, False, torch.float32),
                 ("selected", 2, False, torch.float32), ("dense", 2, True, torch.float32),
                 ("dense", 4, True, torch.float32), ("selected", 2, True, torch.float32)]
        if not smoke:
            cases += [("dense", 4, True, torch.bfloat16), ("selected", 2, True, torch.bfloat16)]
        for mode, count, compiled, dtype in cases:
            name = f"{mode}_M{count}_{'aot_fullgraph' if compiled else 'eager'}_{str(dtype).split('.')[-1]}"
            _run_item(result, "private_custom_op", name,
                      lambda m=mode, c=count, a=compiled, d=dtype: custom_op_case(m, c, a, d, ops, calls))
        result["validation_only_cpu_registration"] = {
            "enabled_only_in_this_process": True,
            "bodies": "attnres._kernels.multiquery.forward/backward",
            "total_actual_interpreter_body_executions": calls,
            "public_api_contract_changed": False,
        }
        # Verify that the temporary private registration has not widened the
        # public contract.  Correctly typed BF16 CPU calls must still reject.
        from attnres import attnres_multi, attnres_selected
        values = torch.randn(3, 2, 17, dtype=torch.bfloat16)
        queries = torch.randn(8, 5, dtype=torch.bfloat16)
        rejected = []
        for function in (lambda: attnres_multi(values, queries[:2]),
                         lambda: attnres_selected(values, queries, torch.zeros(2, 2, dtype=torch.int64))):
            try:
                function()
            except RuntimeError as error:
                assert "CUDA" in str(error)
                rejected.append(True)
            else:
                raise AssertionError("public CUDA/BF16 contract was widened by a validation overlay")
        result["validation_only_cpu_registration"]["public_cpu_rejection_verified"] = all(rejected)
    result["source_sha256_at_end"] = _source_hashes()
    result["sources_changed_during_run"] = (
        result["source_sha256_at_start"] != result["source_sha256_at_end"]
    )
    result["status"] = "passed_surrogate_only" if result["failed"] == 0 else "failed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write complete machine-readable evidence JSON.")
    parser.add_argument("--smoke", action="store_true", help="Run the compact interpreter matrix.")
    parser.add_argument("--skip-custom-ops", action="store_true", help="Run only direct low-level kernels.")
    args = parser.parse_args()
    result = run(smoke=args.smoke, custom_ops=not args.skip_custom_ops)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "passed": result["passed"],
                      "failed": result["failed"], "cuda_qualified": False}), flush=True)
    return int(result["failed"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
