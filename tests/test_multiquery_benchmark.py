"""CPU checks of benchmark accounting and evidence boundaries."""

import json
from pathlib import Path

import pytest
import torch

from benchmarks.multiquery import (
    Case, _phase, campaign, load_cases, logical_traffic, matrix, selected_per_slot_reference,
    single_read_baseline, summarize_cases,
)
from scripts.compile_multiquery_sm90 import occupancy_estimate, parse_ptxas_resources


def test_smoke_covers_required_axes_without_cartesian_explosion():
    cases = matrix("smoke", rows=8)
    dense = [case for case in cases if case.mode == "dense"]
    assert {case.M for case in dense} >= {1, 2, 3, 4, 6, 8}
    assert {case.S for case in dense} >= {1, 25, 37, 49, 73, 129}
    assert {case.D for case in dense} >= {512, 768, 1024, 2048, 4096}
    assert {case.R for case in dense} >= {16, 32, 64, 128}
    assert any(case.D == case.R for case in dense)
    assert {case.M for case in cases if case.mode == "selected"} == {1, 2}
    assert len(cases) == 20
    assert len({case.id for case in cases}) == len(cases)


def test_full_matrix_is_explicitly_smaller_than_cartesian():
    full = matrix("full", rows=8)
    cartesian = matrix("cartesian", rows=8)
    assert len(full) < len(cartesian)
    assert {case.id for case in full} <= {case.id for case in cartesian}
    assert len({case.id for case in full}) == len(full)


def test_no_cuda_is_an_explicit_skip_without_importing_or_launching_api(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "skip.json"
    report = campaign([Case(N=1)], output=output)
    assert report["status"] == "skipped"
    assert report["results"] == []
    assert "no GPU kernels" in report["skip_reason"]
    assert json.loads(output.read_text())["status"] == "skipped"


@pytest.mark.parametrize("device,compiled", [("cpu", False), ("cuda", False), ("cuda", True)])
def test_selected_reference_rounds_bank_gradient_after_all_slots(device, compiled):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA hardware")
    # The two slot contributions are 257 and -256. Rounding each one to
    # BF16 first loses their residual; accumulate in FP32 and cast once.
    values = torch.stack((torch.ones(257, 1), -torch.ones(257, 1))).to(
        device=device, dtype=torch.bfloat16
    ).requires_grad_()
    bank = torch.zeros(1, 1, device=device, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.zeros(257, 2, device=device, dtype=torch.int64)
    function = (torch.compile(selected_per_slot_reference, fullgraph=True, dynamic=False)
                if compiled else selected_per_slot_reference)
    output = function(values, bank, ids)
    upstream = torch.ones_like(output)
    upstream[:, 1] = -1
    upstream[-1, 1] = 0
    gradient, = torch.autograd.grad(output, bank, upstream)
    torch.testing.assert_close(gradient, torch.ones_like(bank), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
def test_compiled_benchmark_reuses_backward_graph_and_restores_compiler_config():
    from benchmarks.multiquery import benchmark_case
    from torch._functorch import config as aot_config

    before = aot_config.donated_buffer
    rows = benchmark_case(Case(S=3, N=7, D=37, R=7, M=2),
                          strategies=("auto",), compiled=True, warmup=1, samples=2,
                          launch_profile=False)
    assert aot_config.donated_buffer == before
    assert all(row["status"] == "passed" for row in rows), rows
    assert any(row["arm"] == "compiled_fused_auto" for row in rows)
    assert any(row["arm"] == "compiled_independent" for row in rows)
    assert all(len(row["timings"]["backward"]["samples_ms"]) == 2 for row in rows)


def test_backward_timing_does_not_recompute_forward():
    calls = []
    value = torch.tensor(2.0, requires_grad=True)
    query = torch.tensor(3.0, requires_grad=True)
    def function(v, q, ids):
        calls.append(1)
        return v * q
    inputs = {"values": value, "query": query, "ids": None,
              "leaves": (value, query), "upstream": torch.tensor(1.0)}
    backward = _phase(function, inputs, "backward")
    assert len(calls) == 1
    for _ in range(3):
        gradients = backward()
        assert gradients[0] == 3 and gradients[1] == 2
    assert len(calls) == 1


def test_logical_traffic_is_not_reported_as_measured_bandwidth():
    case = Case(S=49, N=32, D=1024, R=64, M=4)
    base = logical_traffic(case, "independent")
    fused = logical_traffic(case, "fused_online")
    unknown = logical_traffic(case, "fused_auto")
    assert base["source_value_read_bytes_estimate"] == 4 * fused["source_value_read_bytes_estimate"]
    assert base["key_normalizations_estimate"] == 4 * fused["key_normalizations_estimate"]
    assert unknown["source_value_read_bytes_estimate"] is None
    assert fused["measured_dram_read_bytes"] is None
    assert fused["achieved_dram_bandwidth_GB_s"] is None


def test_selected_reference_uses_only_selected_rows_and_accumulates_duplicate_ids():
    values = torch.randn(3, 5, 7, requires_grad=True)
    bank = torch.randn(8, 3, requires_grad=True)
    ids = torch.tensor([[0, 0], [2, 2], [0, 2], [2, 0], [0, 0]])
    result = selected_per_slot_reference(values, bank, ids)
    assert result.shape == (5, 2, 7)
    torch.testing.assert_close(result[0, 0], result[0, 1])
    grads = torch.autograd.grad(result.sum(), (values, bank))
    assert bool(grads[1][[1, 3, 4, 5, 6, 7]].eq(0).all())
    assert bool(torch.isfinite(grads[0]).all())


def test_single_read_denominator_has_a_vector_leaf_and_no_output_assembly(monkeypatch):
    import attnres
    import benchmarks.multiquery as benchmark
    from validation.multiquery_oracle import multiquery_oracle
    original_make_inputs = benchmark._make_inputs
    monkeypatch.setattr(benchmark, "_make_inputs", lambda *args, **kwargs:
                        original_make_inputs(*args, **kwargs, device="cpu"))
    observed = []
    def reference_single(v, q, *, eps, scale):
        assert q.ndim == 1 and q.is_leaf
        return multiquery_oracle(v, q.unsqueeze(0), eps=eps, scale=scale)[0]
    monkeypatch.setattr(attnres, "attnres", reference_single)
    def measure(function, inputs, **kwargs):
        assert inputs["query"].shape == (3,)
        assert inputs["query"].is_leaf and inputs["query"].grad_fn is None
        assert inputs["upstream"].shape == (5, 7)
        assert function(inputs["values"], inputs["query"], None).shape == (5, 7)
        observed.append(True)
        return {mode: {"median_ms": 1.0} for mode in benchmark.MODES}
    monkeypatch.setattr(benchmark, "_measure_phases", measure)
    row = single_read_baseline(Case(S=3, N=5, D=7, R=3, M=4), seed=7,
                               warmup=0, samples=1, launch_profile=False, resources=None)
    assert row["status"] == "passed" and observed == [True]


def test_all_unsupported_candidates_cannot_be_marked_qualified():
    rows = [{"case_id": "large", "arm": "independent", "status": "passed"},
            {"case_id": "large", "arm": "fused_online", "status": "unsupported_by_resource_policy"}]
    assert summarize_cases(rows)["large"]["status"] == "unsupported"
    rows.append({"case_id": "large", "arm": "fused_routing", "status": "passed"})
    assert summarize_cases(rows)["large"]["status"] == "qualified"


def test_explicit_offline_edges_cover_full_rank_and_selected_k16():
    cases = load_cases(Path(__file__).resolve().parents[1] / "configs" / "multiquery_sm90_edges.json")
    assert any(case.mode == "dense" and case.M == 16 and case.D == case.R == 4096 for case in cases)
    assert any(case.mode == "selected" and case.M == 16 and case.D == case.R == 4096 for case in cases)
    assert any(case.N > 256 for case in cases)


def test_ptxas_resource_parser_retains_post_ptx_spill_evidence():
    log = ("ptxas info : Function properties for kernel\n"
           "  48 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads\n"
           "ptxas info : Used 96 registers, 8192 bytes smem, 392 bytes cmem[0]\n")
    resources = parse_ptxas_resources(log)
    assert resources == {"registers_per_thread": 96, "stack_frame_bytes": 48,
                         "spill_store_bytes": 8, "spill_load_bytes": 12,
                         "static_shared_bytes": 8192}


def test_occupancy_is_a_bound_and_respects_allocation_units():
    resources = occupancy_estimate(registers=128, shared_bytes=0, num_warps=8)
    assert resources["resident_ctas_per_sm_upper_bound"] == 2
    assert resources["active_warp_fraction_upper_bound"] == 0.25
    assert resources["measured_occupancy"] is None
    assert "registers" in resources["limiting_resources"]
    shared = occupancy_estimate(registers=32, shared_bytes=80 * 1024, num_warps=4)
    assert shared["resident_ctas_per_sm_upper_bound"] == 2
    assert shared["limiting_resources"] == ["shared_memory"]


@pytest.mark.parametrize("registers,num_ctas", [(None, 1), (32, 2)])
def test_occupancy_does_not_guess_missing_resources_or_cluster_placement(registers, num_ctas):
    result = occupancy_estimate(registers=registers, shared_bytes=0, num_warps=4, num_ctas=num_ctas)
    assert result["status"] == "unavailable"
    assert result["measured_occupancy"] is None
