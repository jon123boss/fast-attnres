"""CPU equation/derivative gates; these do not qualify CUDA kernel execution."""

import pytest
import torch

from validation.multiquery_oracle import (
    multiquery_backward,
    multiquery_oracle,
    selected_backward,
    selected_oracle,
)
from validation.oracle import oracle as single_bf16_oracle


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


def _container(value, kind):
    return value if kind == "packed" else (list if kind == "list" else tuple)(value.unbind(0))


def _as_tensor(value):
    return value if isinstance(value, torch.Tensor) else torch.stack(tuple(value))


def _single_double(values, query, eps, scale):
    """Separate pointwise reference, without the multi-query einsum path."""
    rank = query.numel()
    tail = values[..., -rank:]
    key = tail / (tail.square().mean(-1, keepdim=True) + eps).sqrt()
    weights = ((key * query).sum(-1) * scale).softmax(0)
    return (weights[..., None] * values).sum(0)


def _close(actual, expected):
    if actual.dtype == torch.bfloat16:
        torch.testing.assert_close(actual, expected, rtol=.05, atol=.05)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-11, atol=2e-11)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 6, 8, 16])
@pytest.mark.parametrize("rank", [1, 5, 11])
def test_dense_is_independent_single_reads(count, rank):
    torch.manual_seed(7100 + count + rank)
    value = torch.randn(5, 2, 3, 11, dtype=torch.float64)
    query = torch.randn(count, rank, dtype=torch.float64) * .25
    expected = torch.stack([_single_double(value, q, 1e-4, -.7) for q in query])
    actual = multiquery_oracle(value, query, eps=1e-4, scale=-.7)
    _close(actual, expected)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 6, 8, 16])
@pytest.mark.parametrize("rank", [5, 17])
def test_bf16_dense_preserves_existing_reference_equations(count, rank):
    torch.manual_seed(7200 + count + rank)
    value = torch.randn(7, 2, 17, dtype=torch.bfloat16, requires_grad=True)
    query = (torch.randn(count, rank, dtype=torch.bfloat16) * .25).requires_grad_()
    actual = multiquery_oracle(value, query, scale=.7)
    expected = torch.stack([single_bf16_oracle(value, q, scale=.7) for q in query])
    upstream = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, (value, query), upstream)
    ge = torch.autograd.grad(expected, (value, query), upstream)
    for a, e in zip((actual, *ga), (expected, *ge)):
        assert a.dtype == torch.bfloat16
        _close(a, e)


# Pairwise coverage deliberately includes the requested realistic source counts,
# common D/R, full-width keys, odd dimensions, and the largest supported M.
_ENVELOPE = [
    (1, 1, 1, 1, 1),
    (3, 3, 7, 3, 3),
    (25, 2, 512, 16, 2),
    (37, 2, 768, 32, 3),
    (49, 2, 1024, 64, 4),
    (73, 1, 2048, 128, 6),
    (129, 1, 4096, 64, 8),
    (49, 1, 1024, 1024, 8),
    (9, 1, 4096, 4096, 16),
]


@pytest.mark.parametrize("shape", _ENVELOPE)
def test_bf16_shape_envelope_and_analytic_gradients(shape):
    sources, tokens, width, rank, count = shape
    torch.manual_seed(7300 + sources)
    value = torch.randn(sources, tokens, width, dtype=torch.bfloat16, requires_grad=True)
    query = (torch.randn(count, rank, dtype=torch.bfloat16) * .125).requires_grad_()
    actual = multiquery_oracle(value, query)
    upstream = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, (value, query), upstream)
    analytic = multiquery_backward(value, query, upstream)
    expected = torch.stack([single_bf16_oracle(value, q) for q in query])
    _close(actual, expected)
    for a, e in zip(analytic, gradients):
        _close(a, e)


@pytest.mark.parametrize("container", ["packed", "list", "tuple"])
@pytest.mark.parametrize("query_container", ["packed", "list", "tuple"])
@pytest.mark.parametrize("layout", ["query_major", "token_major"])
@pytest.mark.parametrize("rank", [3, 7])
def test_dense_analytic_derivative_matches_autograd_for_containers_and_layouts(
    container, query_container, layout, rank
):
    torch.manual_seed(7400)
    values = torch.randn(4, 2, 3, 7, dtype=torch.float64, requires_grad=True)
    queries = (torch.randn(3, rank, dtype=torch.float64) * .4).requires_grad_()
    value_arg, query_arg = _container(values, container), _container(queries, query_container)
    output = multiquery_oracle(value_arg, query_arg, eps=.2, scale=.7, output_layout=layout)
    # A reversed-axis allocation gives a noncontiguous dH in both layouts.
    upstream = torch.randn(*reversed(output.shape), dtype=output.dtype).permute(
        *reversed(range(output.ndim))
    )
    assert not upstream.is_contiguous()
    expected = torch.autograd.grad(output, (values, queries), upstream)
    actual = multiquery_backward(
        value_arg, query_arg, upstream, eps=.2, scale=.7, output_layout=layout
    )
    for original, gradient in zip((value_arg, query_arg), actual):
        assert type(original) is type(gradient)
    for a, e in zip(actual, expected):
        _close(_as_tensor(a), e)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
@pytest.mark.parametrize("layout", ["query_major", "token_major"])
def test_dense_noncontiguous_repeated_sources_and_queries_fold_to_original_producers(dtype, layout):
    torch.manual_seed(7500)
    width, rank = 7, 3
    source_leaves = (
        torch.randn(2, 3, 2 * width, dtype=dtype, requires_grad=True),
        torch.randn(3, 2, width, dtype=dtype, requires_grad=True),
        torch.randn(2, 3, width + 3, dtype=dtype, requires_grad=True),
    )
    query_leaves = (
        torch.randn(2 * rank, dtype=dtype, requires_grad=True),
        torch.randn(rank, dtype=dtype, requires_grad=True),
    )
    first_source = source_leaves[0][..., ::2]
    first_query = query_leaves[0][::2]
    sources = (first_source, source_leaves[1].transpose(0, 1),
               source_leaves[2][..., :width], first_source)
    queries = (first_query, first_query, query_leaves[1], query_leaves[0][::2])
    output = multiquery_oracle(sources, queries, output_layout=layout)
    upstream = torch.randn_like(output)
    ds, dq = multiquery_backward(sources, queries, upstream, output_layout=layout)
    # Only the original view/producer graph performs alias folding here; the
    # closed-form derivatives themselves never call torch.autograd.grad.
    parameters = (*source_leaves, *query_leaves)
    folded = torch.autograd.grad((*sources, *queries), parameters, (*ds, *dq), retain_graph=True)
    expected = torch.autograd.grad(output, parameters, upstream)
    for a, e in zip(folded, expected):
        _close(a, e)


def test_identical_storage_keeps_distinct_source_and_query_gradient_edges():
    torch.manual_seed(7600)
    source_storage = torch.randn(2, 6, dtype=torch.float64)
    query_storage = torch.randn(3, dtype=torch.float64)
    sources = (
        source_storage[:, :5].detach().requires_grad_(),
        source_storage[:, 1:].detach().requires_grad_(),
        source_storage[:, :5].detach().requires_grad_(),
    )
    queries = (
        query_storage.detach().requires_grad_(),
        query_storage.detach().requires_grad_(),
    )
    output = multiquery_oracle(sources, queries)
    upstream = torch.stack((torch.ones_like(output[0]), torch.full_like(output[1], 3.)))
    ds, dq = multiquery_backward(sources, queries, upstream)
    expected = torch.autograd.grad(output, (*sources, *queries), upstream)
    for a, e in zip((*ds, *dq), expected):
        _close(a, e)
    _close(output[0], output[1])
    _close(dq[1], 3 * dq[0])
    assert not torch.allclose(ds[0], ds[1])
    assert sources[0] is not sources[2] and queries[0] is not queries[1]


@pytest.mark.parametrize("count", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("rank", [3, 9])
def test_selected_equals_gathering_corresponding_dense_reads(count, rank):
    torch.manual_seed(7700 + count)
    values = torch.randn(5, 2, 3, 9, dtype=torch.float64)
    bank = torch.randn(11, rank, dtype=torch.float64) * .3
    ids = (torch.arange(6 * count).reshape(2, 3, count) * 3) % 8
    ids[0, 0] = 0  # Repeated slots and deliberately uneven expert occupancy.
    selected = selected_oracle(values, bank, ids, eps=.1, scale=-.4)
    dense = multiquery_oracle(values, bank, eps=.1, scale=-.4, output_layout="token_major")
    expected = torch.gather(dense, -2, ids[..., None].expand(*ids.shape, values.shape[-1]))
    _close(selected, expected)


@pytest.mark.parametrize("container", ["packed", "list", "tuple"])
@pytest.mark.parametrize("count", [1, 2, 4, 16])
@pytest.mark.parametrize("rank", [3, 7])
def test_selected_analytic_gradients_repeated_ids_and_zero_token_experts(container, count, rank):
    torch.manual_seed(7800)
    values = torch.randn(4, 2, 3, 7, dtype=torch.float64, requires_grad=True)
    # E can exceed the dense M limit; selected mode must not need all E reads.
    bank = (torch.randn(23, rank, dtype=torch.float64) * .3).requires_grad_()
    ids = torch.zeros(2, 3, count, dtype=torch.int64)
    ids[1, 0] = 2
    ids[1, 2, -1] = 7
    value_arg = _container(values, container)
    output = selected_oracle(value_arg, bank, ids, eps=.15, scale=.8)
    upstream = torch.randn(7, count, 3, 2, dtype=output.dtype).permute(3, 2, 1, 0)
    expected = torch.autograd.grad(output, (values, bank), upstream)
    ds, db = selected_backward(value_arg, bank, ids, upstream, eps=.15, scale=.8)
    _close(_as_tensor(ds), expected[0])
    _close(db, expected[1])
    unselected = [i for i in range(23) if i not in (0, 2, 7)]
    assert torch.equal(db[unselected], torch.zeros_like(db[unselected]))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_selected_strided_bank_ids_sources_and_shared_producers(dtype):
    torch.manual_seed(7900)
    base = torch.randn(3, 2, 14, dtype=dtype, requires_grad=True)
    other = torch.randn(2, 3, 7, dtype=dtype, requires_grad=True)
    bank_base = torch.randn(3, 22, dtype=dtype, requires_grad=True)
    first = base[..., ::2].transpose(0, 1)
    sources = [first, other, first]
    bank = bank_base[:, ::2].T
    ids_base = torch.tensor([[[0, 99, 0, 99], [3, 99, 0, 99], [3, 99, 3, 99]],
                             [[0, 99, 0, 99], [7, 99, 3, 99], [0, 99, 7, 99]]])
    ids = ids_base[..., ::2]
    assert not bank.is_contiguous() and not ids.is_contiguous() and not first.is_contiguous()
    output = selected_oracle(sources, bank, ids, eps=.01, scale=.5)
    upstream = torch.randn_like(output)
    ds, db = selected_backward(sources, bank, ids, upstream, eps=.01, scale=.5)
    folded = torch.autograd.grad((*sources, bank), (base, other, bank_base), (*ds, db),
                                 retain_graph=True)
    expected = torch.autograd.grad(output, (base, other, bank_base), upstream)
    for a, e in zip(folded, expected):
        _close(a, e)


@pytest.mark.parametrize("mode", ["dense", "selected"])
@pytest.mark.parametrize("requires", [(True, False), (False, True), (True, True)])
def test_selective_gradient_requirements(mode, requires):
    torch.manual_seed(8000)
    values = torch.randn(3, 2, 5, dtype=torch.float64, requires_grad=requires[0])
    queries = torch.randn(8 if mode == "selected" else 3, 2,
                          dtype=torch.float64, requires_grad=requires[1])
    ids = torch.tensor([[0, 0], [2, 0]])
    output = (selected_oracle(values, queries, ids) if mode == "selected"
              else multiquery_oracle(values, queries))
    upstream = torch.randn_like(output)
    analytic = (selected_backward(values, queries, ids, upstream) if mode == "selected"
                else multiquery_backward(values, queries, upstream))
    parameters = tuple(x for x in (values, queries) if x.requires_grad)
    expected = torch.autograd.grad(output, parameters, upstream)
    selected = [g for g, required in zip(analytic, requires) if required]
    for a, e in zip(selected, expected):
        _close(a, e)


@pytest.mark.parametrize("mode", ["dense", "selected"])
@pytest.mark.parametrize("rank", [2, 4])
def test_float64_full_jacobian_gradcheck(mode, rank):
    torch.manual_seed(8100)
    values = (torch.randn(2, 2, 4, dtype=torch.float64) * .2).requires_grad_()
    queries = (torch.randn(8 if mode == "selected" else 3, rank, dtype=torch.float64) * .3)
    queries.requires_grad_()
    ids = torch.tensor([[0, 0], [5, 0]])
    if mode == "selected":
        def function(v, q):
            return selected_oracle(v, q, ids, eps=.05, scale=-.7)
    else:
        def function(v, q):
            return multiquery_oracle(v, q, eps=.05, scale=-.7, output_layout="token_major")
    assert torch.autograd.gradcheck(function, (values, queries), eps=1e-6, atol=2e-7,
                                    rtol=2e-5, fast_mode=False)


@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_analytic_gradients_match_explicit_central_finite_differences(mode):
    torch.manual_seed(8200)
    values = torch.randn(2, 2, 4, dtype=torch.float64) * .3
    queries = torch.randn(8 if mode == "selected" else 3, 2, dtype=torch.float64) * .4
    ids = torch.tensor([[0, 0], [3, 0]])
    forward = ((lambda v, q: selected_oracle(v, q, ids, eps=.2, scale=.7))
               if mode == "selected" else
               (lambda v, q: multiquery_oracle(v, q, eps=.2, scale=.7)))
    upstream = torch.randn_like(forward(values, queries))
    analytic = (selected_backward(values, queries, ids, upstream, eps=.2, scale=.7)
                if mode == "selected" else
                multiquery_backward(values, queries, upstream, eps=.2, scale=.7))
    step = 1e-6
    for parameter_index, parameter in enumerate((values, queries)):
        finite = torch.empty_like(parameter)
        for index in range(parameter.numel()):
            plus, minus = parameter.clone(), parameter.clone()
            plus.reshape(-1)[index] += step
            minus.reshape(-1)[index] -= step
            plus_args, minus_args = [values, queries], [values, queries]
            plus_args[parameter_index], minus_args[parameter_index] = plus, minus
            difference = ((forward(*plus_args) - forward(*minus_args)) * upstream).sum()
            finite.reshape(-1)[index] = difference / (2 * step)
        torch.testing.assert_close(analytic[parameter_index], finite, rtol=2e-6, atol=2e-8)


@pytest.mark.parametrize("mode", ["dense", "selected"])
@pytest.mark.parametrize("sources,scale", [(1, .7), (5, 0.)])
def test_single_source_and_zero_scale_have_exact_expected_derivatives(mode, sources, scale):
    torch.manual_seed(8300)
    value = torch.randn(sources, 2, 5, dtype=torch.float64)
    queries = torch.randn(8 if mode == "selected" else 3, 2, dtype=torch.float64)
    ids = torch.tensor([[0, 0], [3, 0]])
    output = (selected_oracle(value, queries, ids, scale=scale) if mode == "selected"
              else multiquery_oracle(value, queries, scale=scale, output_layout="token_major"))
    count = 2 if mode == "selected" else 3
    expected_output = value.mean(0)[:, None, :].expand(2, count, 5)
    _close(output, expected_output)
    upstream = torch.randn_like(output)
    ds, dq = (selected_backward(value, queries, ids, upstream, scale=scale)
              if mode == "selected" else
              multiquery_backward(value, queries, upstream, scale=scale, output_layout="token_major"))
    _close(ds, upstream.sum(1).expand(sources, 2, 5) / sources)
    assert torch.equal(dq, torch.zeros_like(dq))


def test_zero_initialized_queries_still_receive_a_routing_gradient():
    torch.manual_seed(8400)
    value = torch.randn(3, 2, 5, dtype=torch.float64)
    query = torch.zeros(4, 3, dtype=torch.float64)
    output = multiquery_oracle(value, query)
    _close(output, value.mean(0).expand_as(output))
    upstream = torch.randn_like(output)
    _, dq = multiquery_backward(value, query, upstream)
    assert torch.count_nonzero(dq).item() == dq.numel()


@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_bf16_boundaries_are_autocast_independent(mode):
    torch.manual_seed(8500)
    value = torch.randn(5, 2, 7, dtype=torch.bfloat16, requires_grad=True)
    query = (torch.randn(8 if mode == "selected" else 3, 3, dtype=torch.bfloat16) * .3)
    query.requires_grad_()
    ids = torch.tensor([[0, 0], [3, 0]])
    results = []
    upstream = None
    for enabled in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            output = (selected_oracle(value, query, ids) if mode == "selected"
                      else multiquery_oracle(value, query))
        if upstream is None:
            upstream = torch.randn_like(output)
        gradients = torch.autograd.grad(output, (value, query), upstream)
        assert all(tensor.dtype == torch.bfloat16 for tensor in (output, *gradients))
        results.append((output, *gradients))
    for a, e in zip(*results):
        torch.testing.assert_close(a, e, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_bf16_reference_folds_all_routes_in_fp32_before_input_storage_rounding(mode):
    torch.manual_seed(8550)
    value = torch.randn(5, 37, 11, dtype=torch.bfloat16, requires_grad=True)
    queries = (torch.randn(23 if mode == "selected" else 8, 5, dtype=torch.bfloat16) * .3)
    queries.requires_grad_()
    fv = value.detach().float().requires_grad_()
    fq = queries.detach().float().requires_grad_()
    ids = torch.zeros(37, 4, dtype=torch.int64)
    ids[::7, 1] = 3
    if mode == "selected":
        actual = selected_oracle(value, queries, ids)
        expected = selected_oracle(fv, fq, ids)
    else:
        actual = multiquery_oracle(value, queries)
        expected = multiquery_oracle(fv, fq)
    upstream = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, (value, queries), upstream)
    ge = torch.autograd.grad(expected, (fv, fq), upstream.float())
    # Exact equality here distinguishes cast-before-gather and a single value
    # upcast from references that round each slot or routing branch first.
    for a, e in zip((actual, *ga), (expected, *ge)):
        torch.testing.assert_close(a, e.to(torch.bfloat16), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_no_token_axes_is_one_token_not_an_empty_input(mode):
    values = torch.randn(3, 7, dtype=torch.float64)
    queries = torch.randn(8 if mode == "selected" else 4, 3, dtype=torch.float64)
    if mode == "selected":
        output = selected_oracle(values, queries, torch.tensor([2, 2]))
        expected = torch.stack([_single_double(values, queries[2], 2**-23, 1.)] * 2)
    else:
        output = multiquery_oracle(values, queries, output_layout="token_major")
        expected = torch.stack([_single_double(values, q, 2**-23, 1.) for q in queries])
    _close(output, expected)


@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_empty_leading_dimensions_are_rejected(mode):
    values = torch.empty(3, 0, 7, dtype=torch.float64)
    queries = torch.randn(8 if mode == "selected" else 4, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive"):
        if mode == "selected":
            selected_oracle(values, queries, torch.empty(0, 2, dtype=torch.int64))
        else:
            multiquery_oracle(values, queries)


@pytest.mark.parametrize("ids", [torch.tensor([[0, -1], [0, 0]]),
                                torch.tensor([[0, 8], [0, 0]])])
def test_reference_rejects_invalid_selected_ids(ids):
    with pytest.raises(ValueError, match="in \\[0,E\\)"):
        selected_oracle(torch.randn(3, 2, 5), torch.randn(8, 3), ids)


def test_reference_float32_is_a_validation_dtype_only():
    values = torch.randn(3, 2, 5, dtype=torch.float32)
    queries = torch.randn(2, 3, dtype=torch.float32)
    output = multiquery_oracle(values, queries)
    expected = multiquery_oracle(values.double(), queries.double()).float()
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, expected, rtol=2e-6, atol=2e-6)
