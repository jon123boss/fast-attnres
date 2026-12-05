"""CPU mathematics, gradients, and compatibility for opt-in routed reads."""

from __future__ import annotations

import dataclasses
import sys
import types

import pytest
import torch

from attnres.routing import RoutingTransform, attnres_routed
from validation.routing_oracle import routing_oracle


def _leaf(shape, *, dtype=torch.float64, seed=19):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=dtype, requires_grad=True)


def _call(values, latest=None, **kwargs):
    return attnres_routed(values, latest, backend="reference", **kwargs)


@pytest.mark.parametrize("shape,rank", [((3, 11), 2), ((4, 2, 13), 3),
                                         ((2, 2, 3, 9), 4), ((3, 2, 8), 8)])
@pytest.mark.parametrize("key_norm,query_norm", [(False, False), (False, True),
                                                 (True, False), (True, True)])
def test_affine_norm_equation_against_independent_oracle(shape, rank, key_norm, query_norm):
    values = _leaf(shape)
    latest = _leaf(shape[1:], seed=23)
    key = RoutingTransform(a=_leaf((rank,), seed=1), b=0.3, c=-0.7,
                           d=_leaf((1,), seed=2), rms_norm=key_norm)
    query = RoutingTransform(a=0.6, b=_leaf((), seed=3), c=_leaf((rank,), seed=4),
                             d=-0.1, rms_norm=query_norm)
    args = dict(rank=rank, key=key, query=query, eps=2e-4, scale=0.25)
    actual = _call(values, latest, **args)
    expected = routing_oracle(values, latest, **args)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    inputs = (values, latest, key.a, key.d, query.b, query.c)
    cotangent = _leaf(actual.shape, seed=99).detach()
    gradients = torch.autograd.grad(actual, inputs, cotangent, retain_graph=True)
    expected_gradients = torch.autograd.grad(expected, inputs, cotangent)
    for gradient, expected_gradient in zip(gradients, expected_gradients):
        torch.testing.assert_close(gradient, expected_gradient, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("layout", ["auto", "split", "shared_tail"])
def test_double_precision_gradcheck_all_eight_coefficients(layout):
    values = _leaf((3, 2, 7))
    latest = _leaf((2, 7), seed=10)
    coefficients = tuple(_leaf((2,) if index % 2 else (), seed=index + 30)
                         for index in range(8))

    def evaluate(v, z, *parameters):
        return _call(v, z, rank=2, layout=layout,
                     key=RoutingTransform(*parameters[:4]),
                     query=RoutingTransform(*parameters[4:]), eps=0.05, scale=0.2)

    assert torch.autograd.gradcheck(evaluate, (values, latest, *coefficients),
                                   fast_mode=True, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("layout,rank,query_slice", [("auto", 2, slice(-4, -2)),
                                                     ("shared_tail", 2, slice(-2, None)),
                                                     ("auto", 3, slice(-3, None)),
                                                     ("auto", 4, slice(-4, None))])
def test_exact_latest_slice_and_no_hidden_sqrt_scale(layout, rank, query_slice):
    values = _leaf((4, 2, 8))
    latest = _leaf((2, 8), seed=101)
    key = values[..., -rank:]
    key = key / torch.sqrt(key.square().mean(-1, keepdim=True) + 2**-23)
    query = latest[..., query_slice]
    query = query / torch.sqrt(query.square().mean(-1, keepdim=True) + 2**-23)
    weights = torch.softmax((key * query).sum(-1), dim=0)
    expected = (weights.unsqueeze(-1) * values).sum(0)
    actual = _call(values, latest, rank=rank, layout=layout)
    torch.testing.assert_close(actual, expected)
    latest_gradient, = torch.autograd.grad(actual.square().sum(), latest)
    outside = torch.ones(8, dtype=torch.bool)
    outside[query_slice] = False
    assert torch.count_nonzero(latest_gradient[..., outside]) == 0


def test_latest_is_explicit_and_not_last_source_or_block_sum():
    values = _leaf((3, 2, 9))
    with pytest.raises(ValueError, match="explicit latest"):
        _call(values, rank=2)
    latest = _leaf((2, 9), seed=74)
    actual = _call(values, latest, rank=2)
    wrong = _call(values, values[-1], rank=2)
    assert not torch.allclose(actual, wrong)


def test_zero_initialized_tensor_gate_keeps_learning_signal():
    values = _leaf((3, 2, 9))
    latest = _leaf((2, 9), seed=88)
    gate = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    query = RoutingTransform(a=gate, b=_leaf((2,), seed=7))
    output = _call(values, latest, rank=2, query=query)
    dg, dz = torch.autograd.grad(output.square().sum(), (gate, latest))
    assert torch.count_nonzero(dg) > 0
    torch.testing.assert_close(dz, torch.zeros_like(dz), rtol=0, atol=0)


@pytest.mark.parametrize("query_b", [0.2, torch.tensor(0.2, dtype=torch.float64),
                                     torch.tensor([0.2], dtype=torch.float64),
                                     torch.tensor([0.2, -0.5], dtype=torch.float64)])
def test_static_query_needs_no_latest(query_b):
    values = _leaf((3, 2, 9))
    query = RoutingTransform(a=0, b=query_b)
    actual = _call(values, rank=2, query=query)
    expected = routing_oracle(values, rank=2, query=query)
    torch.testing.assert_close(actual, expected)


def test_source_specific_static_keys_and_dynamic_query():
    values = _leaf((3, 2, 9))
    latest = _leaf((2, 9), seed=96)
    biases = tuple(_leaf((2,), seed=index + 3) for index in range(3))
    keys = tuple(RoutingTransform(a=0, b=bias) for bias in biases)
    args = dict(rank=2, key=keys)
    actual = _call(values, latest, **args)
    expected = routing_oracle(values, latest, **args)
    torch.testing.assert_close(actual, expected)
    gradients = torch.autograd.grad(actual.square().sum(), (latest, *biases))
    assert all(torch.count_nonzero(gradient) for gradient in gradients)


def test_mixed_static_and_dynamic_source_keys():
    values = _leaf((3, 2, 9))
    latest = _leaf((2, 9), seed=96)
    keys = (RoutingTransform(a=0, b=_leaf((2,), seed=2)),
            RoutingTransform(a=_leaf((), seed=3), c=0.3, rms_norm=False),
            RoutingTransform(b=_leaf((2,), seed=4)))
    args = dict(rank=2, key=keys, query=RoutingTransform(a=0.4, b=-0.2))
    actual = _call(values, latest, **args)
    expected = routing_oracle(values, latest, **args)
    torch.testing.assert_close(actual, expected)
    inputs = (values, latest, keys[0].b, keys[1].a, keys[2].b)
    a_grad = torch.autograd.grad(actual.square().sum(), inputs, retain_graph=True)
    e_grad = torch.autograd.grad(expected.square().sum(), inputs)
    for a, e in zip(a_grad, e_grad):
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-10)


def test_shared_static_key_makes_uniform_mixture():
    values = _leaf((4, 2, 9))
    latest = _leaf((2, 9), seed=94)
    output = _call(values, latest, rank=2, key=RoutingTransform(a=0, b=0.6))
    torch.testing.assert_close(output, values.mean(0))


def test_independent_projections_and_projection_gradcheck():
    values = _leaf((3, 2, 5))
    latest = _leaf((2, 5), seed=92)
    key_weight = _leaf((2, 5), seed=11)
    query_weight = _leaf((2, 5), seed=12)

    def evaluate(v, z, wk, wq):
        return _call(v, z, rank=2, layout="projected", eps=0.03, scale=0.2,
                     key=RoutingTransform(projection=wk, c=0.3, d=0.4),
                     query=RoutingTransform(projection=wq, a=0.7, b=-0.3))

    assert torch.autograd.gradcheck(evaluate, (values, latest, key_weight, query_weight),
                                   fast_mode=True)
    actual = evaluate(values, latest, key_weight, query_weight)
    expected = routing_oracle(values, latest, rank=2, layout="projected", eps=0.03, scale=0.2,
                              key=RoutingTransform(projection=key_weight, c=0.3, d=0.4),
                              query=RoutingTransform(projection=query_weight, a=0.7, b=-0.3))
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_writer_projected_inputs_preserve_upstream_gradient():
    writer = _leaf((3, 2, 5))
    writer_weight = _leaf((11, 5), seed=43)  # one [D+R] writer projection
    output = torch.nn.functional.linear(writer, writer_weight)
    values, key_inputs = output[..., :9], output[..., 9:]
    static_query = RoutingTransform(a=0, b=_leaf((2,), seed=3))
    args = dict(rank=2, layout="projected", key_inputs=key_inputs, query=static_query)
    actual = _call(values, **args)
    expected = routing_oracle(values, **args)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    a_grad = torch.autograd.grad(actual.square().sum(), (writer, writer_weight), retain_graph=True)
    e_grad = torch.autograd.grad(expected.square().sum(), (writer, writer_weight))
    for a, e in zip(a_grad, e_grad):
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-10)


def test_preprojected_query_without_latest_and_all_feature_gradients():
    values = _leaf((3, 2, 7))
    keys = _leaf((3, 2, 2), seed=33)
    query_input = _leaf((2, 2), seed=34)

    def evaluate(v, k, q):
        return _call(v, rank=2, key_inputs=k, query_input=q, layout="projected", scale=0.3)

    assert torch.autograd.gradcheck(evaluate, (values, keys, query_input), fast_mode=True)
    actual = evaluate(values, keys, query_input)
    expected = routing_oracle(values, rank=2, key_inputs=tuple(keys.unbind()),
                              query_input=query_input, layout="projected", scale=0.3)
    torch.testing.assert_close(actual, expected)


def test_strided_alias_sources_and_latest_share_ordinary_autograd_edges():
    backing = _leaf((2, 3, 18))
    source = backing[..., ::2].transpose(0, 1)
    other = backing[..., 1::2].transpose(0, 1)
    sources = (source, other, source)
    actual = _call(sources, other, rank=2)
    expected = routing_oracle(sources, other, rank=2)
    torch.testing.assert_close(actual, expected)
    a_grad, = torch.autograd.grad(actual.square().sum(), backing, retain_graph=True)
    e_grad, = torch.autograd.grad(expected.square().sum(), backing)
    torch.testing.assert_close(a_grad, e_grad, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_precision_storage_and_one_source_exactness(dtype):
    values = _leaf((1, 2, 9), dtype=dtype)
    latest = _leaf((2, 9), dtype=dtype, seed=25)
    output = _call(values, latest, rank=2)
    assert output.dtype == dtype
    torch.testing.assert_close(output, values[0], rtol=0, atol=0)
    value_grad, latest_grad = torch.autograd.grad(output.sum(), (values, latest))
    torch.testing.assert_close(value_grad, torch.ones_like(values), rtol=0, atol=0)
    torch.testing.assert_close(latest_grad, torch.zeros_like(latest), rtol=0, atol=0)


@pytest.mark.parametrize("dtype,tolerance", [(torch.bfloat16, 0.05), (torch.float32, 3e-5)])
def test_lower_precision_forward_and_all_edge_gradients(dtype, tolerance):
    values = _leaf((4, 2, 9), dtype=dtype)
    latest = _leaf((2, 9), dtype=dtype, seed=67)
    parameters = tuple(_leaf((2,), dtype=dtype, seed=index + 100) for index in range(8))
    key, query = RoutingTransform(*parameters[:4]), RoutingTransform(*parameters[4:])
    actual = _call(values, latest, rank=2, key=key, query=query, eps=0.03, scale=0.1)
    expected = routing_oracle(values, latest, rank=2, key=key, query=query, eps=0.03, scale=0.1)
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    inputs = (values, latest, *parameters)
    a_grad = torch.autograd.grad(actual.float().square().sum(), inputs, retain_graph=True)
    e_grad = torch.autograd.grad(expected.float().square().sum(), inputs)
    for a, e in zip(a_grad, e_grad):
        assert torch.isfinite(a).all()
        assert a.dtype == e.dtype
        torch.testing.assert_close(a, e, rtol=tolerance, atol=tolerance)


def test_no_implicit_cpu_backend_fallback():
    values = torch.randn(3, 2, 9, dtype=torch.bfloat16)
    latest = torch.randn(2, 9, dtype=torch.bfloat16)
    for backend in ("auto", "triton"):
        with pytest.raises(RuntimeError, match="CUDA BF16"):
            attnres_routed(values, latest, rank=2, backend=backend)


@pytest.mark.parametrize("kwargs,error,match", [
    ({"rank": True}, TypeError, "integer"),
    ({"rank": 0}, ValueError, "1<=R<=D"),
    ({"rank": 10}, ValueError, "1<=R<=D"),
    ({"layout": "unknown"}, ValueError, "layout"),
    ({"layout": "split", "rank": 3}, ValueError, "even rank"),
    ({"layout": "projected"}, ValueError, "key_inputs"),
    ({"eps": 0}, ValueError, "positive"),
    ({"scale": float("nan")}, ValueError, "finite"),
    ({"key": RoutingTransform(a=True)}, TypeError, "real scalar"),
    ({"key": RoutingTransform(a=float("inf"))}, ValueError, "finite"),
    ({"key": RoutingTransform(a=torch.ones(3))}, ValueError, "scalar"),
    ({"query": RoutingTransform(d=torch.ones(2, 2))}, ValueError, "scalar"),
    ({"query": RoutingTransform(a=torch.ones(2, dtype=torch.int32))}, TypeError, "floating"),
    ({"key": RoutingTransform(rms_norm=1)}, TypeError, "bool"),
    ({"key": RoutingTransform(projection=torch.ones(9, 2))}, ValueError, "shape"),
    ({"key": [RoutingTransform()]}, ValueError, "count"),
    ({"key_inputs": torch.ones(3, 1, 2)}, ValueError, "shape"),
    ({"key_inputs": [torch.ones(2, 2)]}, ValueError, "count"),
    ({"key_inputs": [torch.ones(2, 2), torch.ones(2, 2, dtype=torch.bfloat16),
                      torch.ones(2, 2)]}, TypeError, "same dtype"),
    ({"query_input": torch.ones(1, 2)}, ValueError, "shape"),
    ({"query_input": torch.ones(2, 2), "query": RoutingTransform(projection=torch.ones(2, 9))},
     ValueError, "mutually exclusive"),
    ({"key_inputs": torch.ones(3, 2, 2), "key": RoutingTransform(projection=torch.ones(2, 9))},
     ValueError, "mutually exclusive"),
])
def test_invalid_routing_metadata(kwargs, error, match):
    values = _leaf((3, 2, 9))
    latest = _leaf((2, 9))
    arguments = {"rank": 2, **kwargs}
    with pytest.raises(error, match=match):
        _call(values, latest, **arguments)


@pytest.mark.parametrize("values,error", [([], ValueError), ((), ValueError),
                                          ([1, 2], TypeError), (torch.empty(0, 3), ValueError),
                                          (torch.empty(3, 0, 9), ValueError),
                                          (torch.empty(3), ValueError),
                                          ([torch.empty(2), torch.empty(3)], ValueError),
                                          ([torch.empty(())], ValueError)])
def test_invalid_sources(values, error):
    with pytest.raises(error):
        _call(values, rank=1, query=RoutingTransform(a=0, b=1))


def test_fullgraph_reference_compile_and_changed_inputs():
    parameter = _leaf((2,), dtype=torch.float32)

    def evaluate(values, latest):
        return _call(values, latest, rank=2, query=RoutingTransform(a=parameter, b=0.1))

    compiled = torch.compile(evaluate, backend="eager", fullgraph=True, dynamic=False)
    for seed in (10, 21):
        values = _leaf((3, 2, 9), dtype=torch.float32, seed=seed)
        latest = _leaf((2, 9), dtype=torch.float32, seed=seed + 1)
        actual, expected = compiled(values, latest), evaluate(values, latest)
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual.sum(), parameter)
        assert torch.isfinite(gradient).all()


def test_legacy_auto_dispatch_passes_original_tensors_and_arguments(monkeypatch):
    import attnres.api
    from torch._subclasses.fake_tensor import FakeTensorMode

    calls = []
    sentinel = object()

    def unchanged(values, query, *, eps, scale):
        calls.append((values, query, eps, scale))
        return sentinel

    monkeypatch.setattr(attnres.api, "attnres", unchanged)
    with FakeTensorMode():
        values = torch.empty(3, 2, 9, device="cuda", dtype=torch.bfloat16)
        query = torch.empty(2, device="cuda", dtype=torch.bfloat16)
        result = attnres_routed(values, rank=2, query=RoutingTransform(a=0, b=query),
                                eps=0.01, scale=0.5)
    assert result is sentinel
    assert calls == [(values, query, 0.01, 0.5)]


def test_explicit_triton_dispatch_forces_new_kernel_and_retains_tensor_zero(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    calls = []

    def candidate(*args, **kwargs):
        calls.append((args, kwargs))
        return "candidate"

    module = types.ModuleType("attnres._kernels.routed")
    module.routed_attnres = candidate
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with FakeTensorMode():
        values = torch.empty(3, 2, 9, device="cuda", dtype=torch.bfloat16)
        latest = torch.empty(2, 9, device="cuda", dtype=torch.bfloat16)
        bias = torch.empty(2, device="cuda", dtype=torch.bfloat16)
        static = RoutingTransform(a=0, b=bias)
        assert attnres_routed(values, rank=2, query=static, backend="triton") == "candidate"
        gate = torch.zeros(2, device="cuda", dtype=torch.float32, requires_grad=True)
        dynamic = dataclasses.replace(static, a=gate)
        assert attnres_routed(values, latest, rank=2, query=dynamic) == "candidate"
    assert calls[0][1]["query"] is static
    assert calls[1][1]["query"] is dynamic
    assert calls[1][1]["query_offset"] == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA routed backward")
@pytest.mark.parametrize("key_gain,shift", [(1., None), (0., .1), (-.8, .1)])
def test_normalized_scalar_gains_match_fp64(key_gain, shift):
    torch.manual_seed(19463)
    rank = 64
    values = torch.randn(5, 32, 128, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(32, rank, device="cuda")
    probe = torch.randn_like(values[0])
    bias = torch.linspace(-shift, shift, rank, device="cuda") if shift else 0.
    scale = rank**-.5
    def gains(dtype):
        return tuple(torch.tensor(v, device="cuda", dtype=dtype, requires_grad=True)
                     for v in (key_gain, -.75))
    a, c = gains(torch.float32)
    result = attnres_routed(tuple(values.unbind()), rank=rank, query_input=q,
                            key=RoutingTransform(c=a, d=bias), query=RoutingTransform(c=c, d=bias),
                            eps=1e-6, scale=scale, backend="triton")
    actual = torch.autograd.grad(result, (a, c), probe)
    a, c = gains(torch.float64)
    k = torch.nn.functional.rms_norm(values[..., -rank:].double()*a + bias, (rank,), eps=1e-6)
    query = torch.nn.functional.rms_norm(q.double()*c + bias, (rank,), eps=1e-6)
    weights = ((k * query).sum(-1)*scale).softmax(0)
    mixed = (weights[..., None] * values.double()).sum(0)
    expected = torch.autograd.grad(mixed, (a, c), probe.double())
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed.double(), reference, atol=2e-7, rtol=.002)
