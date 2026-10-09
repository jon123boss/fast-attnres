"""Public contracts and compiler plumbing, runnable without a CUDA device.

Fake/meta checks exercise shapes and autograd registration, not kernel
numerics.  CUDA execution and numerical comparisons live separately in
``test_multiquery_cuda.py`` and the qualification runner.
"""

from __future__ import annotations

import importlib
import inspect
import gc
import os
from pathlib import Path
import subprocess
import sys
import weakref

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from attnres import attnres, attnres_multi, attnres_selected
from attnres._kernels.multiquery_ops import multiquery_backward, multiquery_with_aux


def _values(container="packed", *, device="cpu", shape=(3, 2, 9)):
    packed = torch.empty(shape, dtype=torch.bfloat16, device=device)
    if container == "packed":
        return packed
    return {"list": list, "tuple": tuple}[container](packed.unbind(0))


def _queries(container="packed", *, device="cpu", count=2, rank=3):
    packed = torch.empty((count, rank), dtype=torch.bfloat16, device=device)
    if container == "packed":
        return packed
    return {"list": list, "tuple": tuple}[container](packed.unbind(0))


def test_import_and_cpu_rejection_do_not_load_triton():
    script = r'''
import importlib.abc
import sys
import torch
class RejectTriton(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            raise AssertionError("CPU public validation imported Triton")
sys.meta_path.insert(0, RejectTriton())
from attnres import attnres_multi, attnres_selected
v = torch.empty((3,2,9), dtype=torch.bfloat16)
q = torch.empty((2,3), dtype=torch.bfloat16)
ids = torch.zeros((2,2), dtype=torch.int64)
for inputs in (v, list(v.unbind(0)), tuple(v.unbind(0))):
    for call in (lambda:attnres_multi(inputs,q),
                 lambda:attnres_multi(inputs,q[:1]),
                 lambda:attnres_selected(inputs,q,ids)):
        try:
            call()
        except RuntimeError as error:
            assert "CUDA" in str(error)
        else:
            raise AssertionError("CPU production input was accepted")
assert "triton" not in sys.modules
'''
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    result = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_original_single_query_export_and_signature_are_unchanged():
    from attnres.api import attnres as original

    assert attnres is original
    assert tuple(inspect.signature(attnres).parameters) == ("values", "query", "eps", "scale")
    assert inspect.signature(attnres).parameters["eps"].default == 2**-23


@pytest.mark.parametrize("container", ["packed", "list", "tuple"])
@pytest.mark.parametrize("query_container", ["packed", "list", "tuple"])
def test_valid_cpu_inputs_reject_at_cuda_boundary(container, query_container):
    with pytest.raises(RuntimeError, match="CUDA"):
        attnres_multi(_values(container), _queries(query_container))
    with pytest.raises(RuntimeError, match="CUDA"):
        attnres_selected(_values(container), _queries(), torch.zeros((2, 2), dtype=torch.int64))


@pytest.mark.parametrize("queries,error,message", [
    (None, TypeError, "queries"),
    (17, TypeError, "queries"),
    ([], ValueError, "M"),
    ([None], TypeError, "tensors"),
    (torch.empty(3, dtype=torch.bfloat16), ValueError, "shape"),
    (torch.empty(2, 2, 3, dtype=torch.bfloat16), ValueError, "shape"),
    (torch.empty(0, 3, dtype=torch.bfloat16), ValueError, "positive"),
    (torch.empty(2, 0, dtype=torch.bfloat16), ValueError, "positive"),
    (torch.empty(17, 3, dtype=torch.bfloat16), ValueError, "M"),
    (torch.empty(2, 10, dtype=torch.bfloat16), ValueError, "R"),
    (torch.empty(2, 3), TypeError, "BF16"),
    ([torch.empty(3, dtype=torch.bfloat16), torch.empty(4, dtype=torch.bfloat16)],
     ValueError, "shape"),
    ([torch.empty(3, dtype=torch.bfloat16), torch.empty(3)], TypeError, "BF16"),
    ([torch.empty(3, dtype=torch.bfloat16), torch.empty(1, 3, dtype=torch.bfloat16)],
     ValueError, "shape"),
    ([torch.empty(3, dtype=torch.bfloat16), torch.empty(3, device="meta",
                                                   dtype=torch.bfloat16)],
     TypeError, "device"),
])
def test_query_contract_errors(queries, error, message):
    with pytest.raises(error, match=message):
        attnres_multi(_values(), queries)


@pytest.mark.parametrize("values,error,message", [
    (None, TypeError, "values"),
    ([], ValueError, "S"),
    ([None], TypeError, "tensors"),
    (torch.empty(9, dtype=torch.bfloat16), ValueError, "shape"),
    (torch.empty(0, 2, 9, dtype=torch.bfloat16), ValueError, "S"),
    (torch.empty(130, 2, 9, dtype=torch.bfloat16), ValueError, "S"),
    (torch.empty(2, 0, 9, dtype=torch.bfloat16), ValueError, "positive"),
    (torch.empty(2, 2, 0, dtype=torch.bfloat16), ValueError, "D"),
    (torch.empty(2, 2, 8193, dtype=torch.bfloat16), ValueError, "D"),
    (torch.empty(3, 2, 9), TypeError, "BF16"),
    ([torch.empty((), dtype=torch.bfloat16)], ValueError, "shape"),
    ([torch.empty(2, 9, dtype=torch.bfloat16), torch.empty(3, 9, dtype=torch.bfloat16)],
     ValueError, "shape"),
    ([torch.empty(2, 9, dtype=torch.bfloat16), torch.empty(2, 9)], TypeError, "dtype"),
    ([torch.empty(2, 9, dtype=torch.bfloat16),
      torch.empty(2, 9, device="meta", dtype=torch.bfloat16)], TypeError, "device"),
    (torch.empty(3, 2, 9, device="meta", dtype=torch.bfloat16), TypeError, "device"),
])
def test_source_contract_errors(values, error, message):
    with pytest.raises(error, match=message):
        attnres_multi(values, _queries())


@pytest.mark.parametrize("mode", ["multi", "selected"])
@pytest.mark.parametrize("container", ["packed", "list"])
@pytest.mark.parametrize("kwargs,error,message", [
    ({"eps": 0}, ValueError, "eps"),
    ({"eps": -1}, ValueError, "eps"),
    ({"eps": float("nan")}, ValueError, "eps"),
    ({"eps": True}, TypeError, "eps"),
    ({"scale": float("inf")}, ValueError, "scale"),
    ({"scale": float("nan")}, ValueError, "scale"),
    ({"scale": "1"}, TypeError, "scale"),
    ({"scale": torch.tensor(1.0)}, TypeError, "scale"),
    ({"strategy": "invalid"}, ValueError, "strategy"),
    ({"strategy": None}, TypeError, "strategy"),
])
def test_scalar_and_strategy_validation(mode, container, kwargs, error, message):
    with pytest.raises(error, match=message):
        if mode == "multi":
            attnres_multi(_values(container), _queries(), **kwargs)
        else:
            attnres_selected(_values(container), _queries(),
                             torch.zeros((2, 2), dtype=torch.int64), **kwargs)


@pytest.mark.parametrize("layout,error", [("NM", ValueError), ([], TypeError)])
def test_output_layout_errors(layout, error):
    with pytest.raises(error, match="output_layout"):
        attnres_multi(_values(), _queries(), output_layout=layout)


@pytest.mark.parametrize("bank,error,message", [
    ([], TypeError, "query_bank"),
    (torch.empty(3, dtype=torch.bfloat16), ValueError, "shape"),
    (torch.empty(0, 3, dtype=torch.bfloat16), ValueError, "positive"),
    (torch.empty(8, 0, dtype=torch.bfloat16), ValueError, "positive"),
    (torch.empty(8, 3), TypeError, "BF16"),
])
def test_selected_bank_errors(bank, error, message):
    with pytest.raises(error, match=message):
        attnres_selected(_values(), bank, torch.zeros((2, 2), dtype=torch.int64))


@pytest.mark.parametrize("ids,error,message", [
    (None, TypeError, "tensor"),
    ([[0, 1]], TypeError, "tensor"),
    (torch.zeros(2, dtype=torch.int64), ValueError, "shape"),
    (torch.zeros(3, 2, dtype=torch.int64), ValueError, "leading"),
    (torch.zeros(2, 0, dtype=torch.int64), ValueError, "K"),
    (torch.zeros(2, 17, dtype=torch.int64), ValueError, "K"),
    (torch.zeros(2, 2), TypeError, "int32 or int64"),
    (torch.zeros(2, 2, dtype=torch.int16), TypeError, "int32 or int64"),
    (torch.zeros(2, 2, dtype=torch.bool), TypeError, "int32 or int64"),
    (torch.empty(2, 2, dtype=torch.int64, device="meta"), TypeError, "device"),
])
def test_selected_id_metadata_errors(ids, error, message):
    with pytest.raises(error, match=message):
        attnres_selected(_values(), _queries(count=8), ids)


@pytest.mark.parametrize("layout", ["query_major", "token_major"])
@pytest.mark.parametrize("query_container", ["packed", "list", "tuple"])
def test_m1_delegates_to_original_operation_and_only_adds_view(monkeypatch, layout,
                                                            query_container):
    module = importlib.import_module("attnres.multiquery")
    values = _values("tuple")
    queries = _queries(query_container, count=1)
    result = torch.arange(18, dtype=torch.float32).reshape(2, 9)
    calls = []

    def single(given_values, given_query, *, eps, scale):
        calls.append((given_values, given_query, eps, scale))
        return result

    monkeypatch.setattr(module, "_single_attnres", single)
    output = attnres_multi(values, queries, output_layout=layout, eps=1e-4,
                          scale=-2.0, strategy="routing")
    assert len(calls) == 1
    assert calls[0][0] is values
    assert calls[0][1].shape == (3,)
    assert calls[0][2:] == (1e-4, -2.0)
    if query_container != "packed":
        assert calls[0][1] is queries[0]
    assert output._base is result._base
    assert output.shape == ((1, 2, 9) if layout == "query_major" else (2, 1, 9))


class _NoSourcePacking(TorchDispatchMode):
    def __init__(self, source_shape):
        super().__init__()
        self.source_shape = source_shape

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.stack.default, torch.ops.aten.cat.default):
            if any(tuple(tensor.shape) == self.source_shape for tensor in args[0]):
                raise AssertionError("source packing occurred")
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("container", ["packed", "list", "tuple"])
@pytest.mark.parametrize("layout", ["query_major", "token_major"])
@pytest.mark.parametrize("count", [2, 3, 4, 6, 8, 16])
def test_public_fake_cuda_shapes_without_source_packing(container, layout, count):
    with FakeTensorMode():
        values = _values(container, device="cuda", shape=(3, 2, 4, 16))
        queries = _queries("list", device="cuda", count=count, rank=5)
        # Every query is a separate graph edge, including repeated objects.
        queries[1] = queries[0]
        with _NoSourcePacking((2, 4, 16)):
            output = attnres_multi(values, queries, output_layout=layout)
        assert output.shape == ((count, 2, 4, 16) if layout == "query_major" else
                                (2, 4, count, 16))
        assert output.dtype == torch.bfloat16
        assert output.is_cuda


@pytest.mark.parametrize("count", [1, 2, 16])
@pytest.mark.parametrize("leading", [(), (2,), (2, 3)])
def test_selected_fake_cuda_shape_with_small_k_and_unbounded_bank(count, leading):
    with FakeTensorMode():
        values = _values("tuple", device="cuda", shape=(3, *leading, 16))
        bank = _queries(device="cuda", count=37, rank=5)
        ids = torch.empty((*leading, count), dtype=torch.int32, device="cuda")
        output = attnres_selected(values, bank, ids)
        assert output.shape == (*leading, count, 16)
        assert output.dtype == torch.bfloat16


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("device", ["meta", "cuda"])
def test_custom_op_fake_forward_and_backward_shapes(packed, selected, device):
    with FakeTensorMode():
        sources = [_values(device=device, shape=(3, 2, 4, 16))] if packed else [
            torch.empty((2, 4, 16), device=device, dtype=torch.bfloat16) for _ in range(3)
        ]
        queries = _queries(device=device, count=9 if selected else 4, rank=5)
        ids = (torch.empty((2, 4, 2), device=device, dtype=torch.int64) if selected else None)
        count = 2 if selected else 4
        aux = multiquery_with_aux(sources, queries, ids, packed, 2**-23, 1.0,
                                 "routing", "token_major")
        assert [tuple(t.shape) for t in aux] == [
            (2, 4, count, 16), (8, count, 16), (3, 8), (3, 8, count), (2, 8, count)
        ]
        assert aux[0].dtype == torch.bfloat16
        assert all(t.dtype == torch.float32 for t in aux[1:])
        grads = multiquery_backward(sources, queries, ids, packed, aux[1],
                                   torch.empty_like(aux[0]), *aux[2:], 1.0, "token_major")
        assert [tuple(t.shape) for t in grads] == [
            *[tuple(t.shape) for t in sources], tuple(queries.shape)
        ]
        assert all(t.dtype == torch.bfloat16 for t in grads)


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("source_grad,query_grad", [(True, True), (True, False), (False, True)])
def test_meta_autograd_auxiliary_and_selective_gradient_contract(selected, source_grad,
                                                              query_grad):
    source = torch.empty((2, 4, 16), device="meta", dtype=torch.bfloat16,
                         requires_grad=source_grad)
    # The same source argument repeated twice must remain two operation edges.
    sources = [source, source]
    queries = torch.empty((9 if selected else 4, 5), device="meta", dtype=torch.bfloat16,
                          requires_grad=query_grad)
    ids = torch.empty((2, 4, 2), device="meta", dtype=torch.int64) if selected else None
    aux = multiquery_with_aux(sources, queries, ids, False, 2**-23, 1.0,
                             "auto", "token_major")
    assert aux[0].requires_grad
    assert not any(value.requires_grad for value in aux[1:])
    inputs = tuple(tensor for tensor in (source, queries) if tensor.requires_grad)
    gradients = torch.autograd.grad(aux[0], inputs, torch.empty_like(aux[0]))
    assert [g.shape for g in gradients] == [t.shape for t in inputs]
    assert all(g.dtype == torch.bfloat16 for g in gradients)


def test_double_backward_has_explicit_first_order_error():
    source = torch.empty((3, 2, 9), device="meta", dtype=torch.bfloat16, requires_grad=True)
    queries = torch.empty((2, 3), device="meta", dtype=torch.bfloat16, requires_grad=True)
    output = multiquery_with_aux([source], queries, None, True, 2**-23, 1.0,
                                "auto", "query_major")[0]
    grad = torch.autograd.grad(output, source, torch.empty_like(output), create_graph=True)[0]
    with pytest.raises(RuntimeError, match="first-order.*double backward"):
        torch.autograd.grad(grad, source, torch.empty_like(grad))


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("packed", [False, True])
def test_public_dense_fullgraph_fake_capture_preserves_dispatch(monkeypatch, count, packed):
    if count == 1:
        pytest.importorskip("triton")
        # Only the unchanged packed M=1 launch policy needs hardware metadata.
        # This is a CPU fake test, not a claim of an H100 execution.
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    torch._dynamo.reset()
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    with FakeTensorMode():
        values = _values("packed" if packed else "tuple", device="cuda")
        queries = _queries("list", device="cuda", count=count)
        compiled = torch.compile(attnres_multi, fullgraph=True, dynamic=False, backend=capture)
        actual = compiled(values, queries, output_layout="token_major")
        assert actual.shape == (2, count, 9)
        # New allocations with identical metadata replay the captured graph.
        fresh = _values("packed" if packed else "tuple", device="cuda")
        compiled(fresh, _queries("list", device="cuda", count=count),
                 output_layout="token_major")
    assert len(graphs) == 1
    targets = [str(node.target) for node in graphs[0].graph.nodes if node.op == "call_function"]
    assert any("_multiquery_forward_with_aux" in target for target in targets) is (count > 1)
    if count == 1:
        assert any("_fixed_tail" in target for target in targets)


@pytest.mark.parametrize("container", ["packed", "list"])
def test_public_selected_fullgraph_fake_capture(container):
    torch._dynamo.reset()
    graphs = []

    def capture(graph, inputs):
        graphs.append(graph)
        return graph.forward

    with FakeTensorMode():
        values = _values(container, device="cuda")
        bank = _queries(device="cuda", count=11)
        ids = torch.empty((2, 2), dtype=torch.int64, device="cuda")
        compiled = torch.compile(attnres_selected, fullgraph=True, dynamic=False, backend=capture)
        assert compiled(values, bank, ids).shape == (2, 2, 9)
        assert compiled(_values(container, device="cuda"), bank,
                        torch.empty_like(ids)).shape == (2, 2, 9)
    assert len(graphs) == 1
    targets = [str(node.target) for node in graphs[0].graph.nodes if node.op == "call_function"]
    assert any("_multiquery_forward_with_aux" in target for target in targets)
    assert not any(".item" in target or "data_ptr" in target for target in targets)


@pytest.mark.parametrize("selected", [False, True])
def test_public_fake_fullgraph_accepts_broadcast_sources_queries_and_ids(selected):
    """Zero physical strides are valid metadata, including selected ID views."""
    torch._dynamo.reset()
    with FakeTensorMode():
        # Sources share both their leading row and feature, but the kernel
        # must return one logical output per row and full-width gradients.
        values = torch.empty((3, 1, 1), device="cuda", dtype=torch.bfloat16).expand(3, 2, 9)
        count = 8 if selected else 4
        queries = torch.empty((1, 3), device="cuda", dtype=torch.bfloat16).expand(count, 3)
        assert values.stride()[-2:] == (0, 0)
        assert queries.stride(0) == 0
        if selected:
            ids = torch.empty((1, 1), device="cuda", dtype=torch.int64).expand(2, 2)
            assert ids.stride() == (0, 0)
            operation = torch.compile(attnres_selected, backend="eager", fullgraph=True)
            output = operation(values, queries, ids)
        else:
            operation = torch.compile(attnres_multi, backend="eager", fullgraph=True)
            output = operation(values, queries, output_layout="token_major")
        assert output.shape == (2, 2 if selected else 4, 9)


def test_meta_autograd_returns_gradients_to_broadcast_producers():
    source_producer = torch.empty((1, 1, 9), device="meta", dtype=torch.bfloat16,
                                  requires_grad=True)
    query_producer = torch.empty((1, 3), device="meta", dtype=torch.bfloat16,
                                 requires_grad=True)
    values, queries = source_producer.expand(3, 2, 9), query_producer.expand(4, 3)
    result = multiquery_with_aux([values], queries, None, True, 2**-23, 1.0,
                                "auto", "token_major")[0]
    gradients = torch.autograd.grad(result, (source_producer, query_producer),
                                    torch.empty_like(result))
    assert [g.shape for g in gradients] == [source_producer.shape, query_producer.shape]


@pytest.mark.parametrize("backward", [False, True])
def test_nonaffine_source_pointer_records_retain_compacted_tensor_storage(monkeypatch, backward):
    """GPU pointer records alone must not outlive their owning source tensors.

    The pointer-record launch is mocked; this CPU regression exercises the
    real row-preparation and keepalive return contract without CUDA execution.
    """
    pytest.importorskip("triton")
    kernel = importlib.import_module("attnres._kernels.multiquery")
    source = torch.empty((2, 3, 7), dtype=torch.bfloat16).transpose(0, 1)
    assert kernel._affine_row_stride(source) is None
    weak_copies = []
    original_prepare = kernel._source_pointer_table

    def observe_preparation(sources):
        result = original_prepare(sources)
        weak_copies.extend(weakref.ref(tensor) for tensor in result[0])
        return result

    class NoOpRecordSetup:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                return None
            return launch

    monkeypatch.setattr(kernel, "_source_pointer_table", observe_preparation)
    monkeypatch.setattr(kernel.fixed_tail, "_source_record_setup", NoOpRecordSetup())
    gradients = [torch.empty(source.shape, dtype=source.dtype)] if backward else None
    records, grad_records, fields, keepalive = kernel._prepare_sources([source], False, gradients)
    gc.collect()
    assert len(weak_copies) == 1
    assert weak_copies[0]() is keepalive[0]
    assert keepalive[0] is not source
    assert keepalive[0].is_contiguous()
    assert keepalive[0].shape == source.shape
    assert records.numel() == (6 if backward else 3)
    assert (grad_records is not None) is backward
    assert fields["RS"] == source.shape[-1]
    # The integer record tensor owns no reference to the copied allocation.
    # This is why launch callers must hold the fourth return through kernels.
    del keepalive
    gc.collect()
    assert weak_copies[0]() is None


@pytest.mark.parametrize("selected", [False, True])
def test_custom_op_fullgraph_aot_meta_forward_and_backward(selected):
    torch._dynamo.reset()

    def operation(values, queries, ids):
        return multiquery_with_aux([values], queries, ids, True, 2**-23, 1.0,
                                   "auto", "token_major")[0]

    values = torch.empty((3, 2, 9), device="meta", dtype=torch.bfloat16, requires_grad=True)
    queries = torch.empty((8 if selected else 4, 3), device="meta", dtype=torch.bfloat16,
                          requires_grad=True)
    ids = torch.empty((2, 2), device="meta", dtype=torch.int64) if selected else None
    compiled = torch.compile(operation, fullgraph=True, dynamic=False, backend="aot_eager")
    output = compiled(values, queries, ids)
    assert output.shape == (2, 2 if selected else 4, 9)
    gradients = torch.autograd.grad(output, (values, queries), torch.empty_like(output))
    assert [g.shape for g in gradients] == [values.shape, queries.shape]


@pytest.mark.skipif(not torch.backends.cuda.is_built(), reason="CPU PyTorch lacks CUDA autograd metadata")
def test_public_fake_cuda_autograd_when_runtime_is_cuda_built():
    with FakeTensorMode():
        values = torch.empty((3, 2, 9), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        queries = torch.empty((4, 3), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        output = attnres_multi(values, queries)
        gradients = torch.autograd.grad(output, (values, queries), torch.empty_like(output))
        assert [g.shape for g in gradients] == [values.shape, queries.shape]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
@pytest.mark.parametrize("mode", ["m1", "m2", "m4", "k2"])
def test_cuda_fullgraph_training_matches_eager_with_changed_inputs(mode):
    pytest.importorskip("triton")
    torch._dynamo.reset()
    count = 8 if mode == "k2" else int(mode[1:])

    def operation(values, queries, ids):
        if mode == "k2":
            return attnres_selected(values, queries, ids)
        return attnres_multi(values, queries)

    compiled = torch.compile(operation, fullgraph=True, dynamic=False)
    for seed in (131, 132):
        torch.manual_seed(seed)
        values = torch.randn((3, 7, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        queries = torch.randn((count, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        reference_values = values.detach().clone().requires_grad_()
        reference_queries = queries.detach().clone().requires_grad_()
        ids = torch.randint(count, (7, 2), device="cuda") if mode == "k2" else None
        actual = compiled(values, queries, ids)
        expected = operation(reference_values, reference_queries, ids)
        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, (values, queries), upstream)
        expected_grads = torch.autograd.grad(expected, (reference_values, reference_queries), upstream)
        for result, reference in zip((actual, *actual_grads), (expected, *expected_grads)):
            torch.testing.assert_close(result, reference, rtol=0.05, atol=0.05)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
@pytest.mark.parametrize("container", ["packed", "list", "tuple"])
@pytest.mark.parametrize("mode", ["dense", "selected"])
@pytest.mark.parametrize("broadcast", ["rows", "features"])
def test_cuda_broadcast_strides_preserve_original_producer_gradients(container, mode, broadcast):
    from validation.multiquery_oracle import multiquery_oracle, selected_oracle

    torch.manual_seed(9910)
    source_shape = (1, 1, 17) if broadcast == "rows" else (3, 5, 1)
    source_producer = torch.randn(source_shape, device="cuda", dtype=torch.bfloat16,
                                  requires_grad=True)
    values = source_producer.expand(3, 5, 17)
    count = 8 if mode == "selected" else 4
    query_shape = (1, 7) if broadcast == "rows" else (count, 1)
    query_producer = (torch.randn(query_shape, device="cuda", dtype=torch.bfloat16) * .125)
    query_producer.requires_grad_()
    queries = query_producer.expand(count, 7)
    inputs = values if container == "packed" else {"list": list, "tuple": tuple}[container](
        values.unbind(0)
    )
    if mode == "selected":
        ids = torch.tensor([[2]], device="cuda", dtype=torch.int64).expand(5, 2)
        actual = attnres_selected(inputs, queries, ids)
        expected = selected_oracle(inputs, queries, ids)
    else:
        actual = attnres_multi(inputs, queries, output_layout="token_major")
        expected = multiquery_oracle(inputs, queries, output_layout="token_major")
    upstream = torch.randn_like(actual)
    parameters = (source_producer, query_producer)
    actual_gradients = torch.autograd.grad(actual, parameters, upstream, retain_graph=True)
    expected_gradients = torch.autograd.grad(expected, parameters, upstream)
    for result, reference in zip((actual, *actual_gradients), (expected, *expected_gradients)):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, reference, rtol=.05, atol=.05)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
@pytest.mark.parametrize("bad_id,id_dtype,compiled", [(-1, "int32", False), (8, "int64", True)])
def test_cuda_selected_invalid_ids_assert_in_isolated_process(bad_id, id_dtype, compiled):
    """Exercise both bound directions without poisoning the pytest CUDA context."""
    script = f'''
import torch
from attnres import attnres_selected

torch.manual_seed(9980)
values = torch.randn((3,2,9), device="cuda", dtype=torch.bfloat16)
bank = torch.randn((8,3), device="cuda", dtype=torch.bfloat16)
ids = torch.zeros((2,2), device="cuda", dtype=torch.{id_dtype})
operation = attnres_selected
if {compiled!r}:
    operation = torch.compile(operation, fullgraph=True)
# A valid first call proves runtime/compiler setup succeeded.  The changed
# IDs replay that specialization, so bounds checks must execute at runtime.
operation(values, bank, ids)
torch.cuda.synchronize()
print("valid_launch_passed", flush=True)
bad = torch.tensor([[0,{bad_id}],[2,3]], device="cuda", dtype=torch.{id_dtype})
try:
    operation(values, bank, bad)
    torch.cuda.synchronize()
except RuntimeError as error:
    message = str(error).lower()
    assert "assert" in message and ("device" in message or "selected_ids" in message), str(error)
    print("bounds_assert_observed", flush=True)
else:
    raise AssertionError("out-of-bounds selected ID was accepted")
'''
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    result = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "valid_launch_passed" in result.stdout
    assert "bounds_assert_observed" in result.stdout
