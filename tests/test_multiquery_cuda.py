"""Hardware qualification gates for the new public APIs.

Every test here requires an actual CUDA device.  Passing CPU semantic tests,
fake propagation, interpreter runs, or offline compilation does not satisfy
these gates.  The H100 qualification script also records numerical metrics.
"""

import pytest
import torch

from validation.multiquery_oracle import multiquery_oracle, selected_oracle

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(),
                       reason="requires actual CUDA hardware; multiquery GPU qualification is pending"),
]


def _container(value, kind):
    return value if kind == "packed" else (list if kind == "list" else tuple)(value.unbind(0))


def _close(actual, expected):
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    # Retain the existing repository's BF16 correctness gate.  This is not a
    # claim of exact equality across different reduction/rounding schedules.
    torch.testing.assert_close(actual, expected, rtol=.05, atol=.05)


def _check(actual, expected, parameters, upstream):
    ga = torch.autograd.grad(actual, parameters, upstream, retain_graph=True)
    ge = torch.autograd.grad(expected, parameters, upstream, retain_graph=True)
    for a, e in zip((actual, *ga), (expected, *ge)):
        _close(a, e)
    return ga


_DENSE_CASES = [
    (1, 1, 1, 1, "packed"),
    (3, 2, 17, 5, "list"),
    (25, 3, 512, 16, "tuple"),
    (37, 4, 768, 32, "packed"),
    (49, 6, 1024, 64, "list"),
    (73, 8, 2048, 128, "tuple"),
    (129, 16, 4096, 4096, "packed"),
]


@pytest.mark.parametrize("sources,width,rank,count", [
    (15, 513, 127, 9), (16, 4096, 64, 8),
    (17, 4099, 129, 3), (129, 2048, 2048, 4),
])
@pytest.mark.parametrize("mode", ["dense", "selected"])
@pytest.mark.parametrize("layout", ["query_major", "token_major"])
def test_staged_backward_source_groups_and_partial_feature_tiles(
    sources, width, rank, count, mode, layout
):
    from attnres import attnres_multi, attnres_selected

    torch.manual_seed(9700 + sources)
    values = torch.randn(sources, 3, 2 * width, device="cuda", dtype=torch.bfloat16,
                         requires_grad=True)
    queries = (torch.randn(count if mode == "dense" else 11, 2 * rank,
                           device="cuda", dtype=torch.bfloat16) * .125).requires_grad_()
    source_arg = tuple(values[..., ::2].unbind(0))
    query_arg = queries[:, ::2]
    if mode == "dense":
        actual = attnres_multi(source_arg, query_arg, output_layout=layout, eps=.01, scale=-.5)
        expected = multiquery_oracle(source_arg, query_arg, output_layout=layout, eps=.01, scale=-.5)
    else:
        ids = torch.arange(3 * count, device="cuda").reshape(3, count) % 5
        actual = attnres_selected(source_arg, query_arg, ids, eps=.01, scale=-.5)
        expected = selected_oracle(source_arg, query_arg, ids, eps=.01, scale=-.5)
    _check(actual, expected, (values, queries), torch.randn_like(actual))


@pytest.mark.parametrize("sources,count,width,rank,container", _DENSE_CASES)
@pytest.mark.parametrize("layout", ["query_major", "token_major"])
def test_dense_cuda_required_envelope_and_independent_single_calls(
    sources, count, width, rank, container, layout
):
    from attnres import attnres, attnres_multi

    torch.manual_seed(9000 + count)
    values = torch.randn(sources, 2, 2 * width, device="cuda", dtype=torch.bfloat16,
                         requires_grad=True)
    queries = (torch.randn(count, 2 * rank, device="cuda", dtype=torch.bfloat16) * .125)
    queries.requires_grad_()
    source_arg = _container(values[..., ::2], container)
    query_arg = _container(queries[:, ::2], "list" if container == "list" else "packed")
    actual = attnres_multi(source_arg, query_arg, output_layout=layout)
    expected = multiquery_oracle(source_arg, query_arg, output_layout=layout)
    single = torch.stack([attnres(source_arg, query) for query in query_arg])
    if layout == "token_major":
        single = single.movedim(0, -2)
    upstream = torch.randn(*reversed(actual.shape), device="cuda", dtype=torch.bfloat16).permute(
        *reversed(range(actual.ndim))
    )
    _check(actual, expected, (values, queries), upstream)
    _check(actual, single, (values, queries), upstream)


@pytest.mark.parametrize("strategy", ["auto", "online", "tiled", "routing"])
@pytest.mark.parametrize("count,width,rank", [(2, 17, 5), (4, 512, 128),
                                             (8, 1024, 64), (16, 17, 17)])
def test_dense_cuda_all_exact_strategy_overrides(strategy, count, width, rank):
    from attnres import attnres_multi

    torch.manual_seed(9100 + count)
    values = torch.randn(5, 3, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    queries = (torch.randn(count, rank, device="cuda", dtype=torch.bfloat16) * .2).requires_grad_()
    actual = attnres_multi(values, queries, eps=.01, scale=-.5, strategy=strategy)
    expected = multiquery_oracle(values, queries, eps=.01, scale=-.5)
    _check(actual, expected, (values, queries), torch.randn_like(actual))


@pytest.mark.parametrize("container", ["packed", "list", "tuple"])
@pytest.mark.parametrize("layout", ["query_major", "token_major"])
def test_dense_one_query_keeps_existing_route_bitwise(container, layout):
    from attnres import attnres, attnres_multi

    torch.manual_seed(9200)
    values = torch.randn(5, 2, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    query = torch.randn(1, 5, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    inputs = _container(values, container)
    actual = attnres_multi(inputs, query, output_layout=layout)
    expected = attnres(inputs, query[0])
    expected = expected.unsqueeze(0 if layout == "query_major" else -2)
    upstream = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, (values, query), upstream, retain_graph=True)
    ge = torch.autograd.grad(expected, (values, query), upstream)
    for a, e in zip((actual, *ga), (expected, *ge)):
        torch.testing.assert_close(a, e, rtol=0, atol=0)


@pytest.mark.parametrize("container", ["list", "tuple"])
@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_cuda_source_lists_no_stack_repeated_sources_and_distinct_storage_aliases(container, mode):
    from attnres import attnres_multi, attnres_selected
    from validation.source_checks import _NoSourceStack

    torch.manual_seed(9300)
    storage = torch.randn(3, 18, device="cuda", dtype=torch.bfloat16)
    first = storage[:, :17].detach().requires_grad_()
    second = storage[:, 1:].detach().requires_grad_()
    source = torch.randn(17, 3, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sources = [first, second, source.T, first]
    if container == "tuple":
        sources = tuple(sources)
    query_storage = torch.randn(5, device="cuda", dtype=torch.bfloat16)
    q1 = query_storage.detach().requires_grad_()
    q2 = query_storage.detach().requires_grad_()
    bank = torch.randn(11, 10, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[0, 0], [3, 0], [3, 3]], device="cuda", dtype=torch.int32)
    if mode == "dense":
        parameters = (first, second, source, q1, q2)
        forward = lambda: attnres_multi(sources, [q1, q1, q2])
        expected = multiquery_oracle(sources, [q1, q1, q2])
    else:
        parameters = (first, second, source, bank)
        forward = lambda: attnres_selected(sources, bank[:, ::2], ids)
        expected = selected_oracle(sources, bank[:, ::2], ids)
    with _NoSourceStack({(3, 17)}, {4}):
        actual = forward()
        upstream = torch.randn_like(actual)
        gradients = torch.autograd.grad(actual, parameters, upstream, retain_graph=True)
    reference_gradients = torch.autograd.grad(expected, parameters, upstream)
    for a, e in zip((actual, *gradients), (expected, *reference_gradients)):
        _close(a, e)


@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_cuda_nonaffine_source_preparation_keeps_compacted_storage_alive(mode):
    from attnres import attnres_multi, attnres_selected
    from validation.source_checks import _NoSourceStack

    # Both leading axes exceed one.  Unlike an [N,D] transpose, flattening
    # [2,3,D] below is non-affine and must create a per-source compact copy.
    # Its allocation must remain alive after records are constructed and while
    # outputs/routing scratch are allocated and consumed by subsequent kernels.
    fixtures = []
    for seed in (9310, 9311, 9312):
        torch.manual_seed(seed)
        original = torch.randn(3, 2, 34, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        other = torch.randn(2, 3, 21, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        query = torch.randn(11 if mode == "selected" else 4, 5, device="cuda",
                            dtype=torch.bfloat16, requires_grad=True)
        fixtures.append((original, other, query))
    ids = torch.tensor([[[0, 0], [3, 0], [3, 3]], [[7, 0], [0, 0], [0, 7]]], device="cuda")
    for original, other, query in (*fixtures, fixtures[0]):
        first = original.transpose(0, 1)[..., ::2]
        sources = [first, other[..., :17], first]
        with _NoSourceStack({(2, 3, 17)}, {3}):
            actual = (attnres_selected(sources, query, ids) if mode == "selected"
                      else attnres_multi(sources, query))
            upstream = torch.randn_like(actual)
            gradients = torch.autograd.grad(actual, (original, other, query), upstream,
                                            retain_graph=True)
        expected = (selected_oracle(sources, query, ids) if mode == "selected"
                    else multiquery_oracle(sources, query))
        expected_gradients = torch.autograd.grad(expected, (original, other, query), upstream)
        for a, e in zip((actual, *gradients), (expected, *expected_gradients)):
            _close(a, e)


@pytest.mark.parametrize("count,width,rank,container", [(1, 512, 16, "packed"),
                                                      (2, 1024, 64, "list"),
                                                      (3, 17, 17, "tuple"),
                                                      (4, 17, 5, "packed"),
                                                      (8, 17, 5, "list"),
                                                      (16, 17, 5, "tuple")])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_selected_cuda_repeated_uneven_ids_and_unused_bank_rows(count, width, rank, container, id_dtype):
    from attnres import attnres, attnres_selected

    torch.manual_seed(9400 + count)
    values = torch.randn(5, 3, 2 * width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bank = (torch.randn(23, 2 * rank, device="cuda", dtype=torch.bfloat16) * .2).requires_grad_()
    raw_ids = torch.zeros(3, count * 2, device="cuda", dtype=id_dtype)
    raw_ids[1, ::2] = 3
    raw_ids[2, -2] = 7
    ids = raw_ids[:, ::2]
    inputs, query_bank = _container(values[..., ::2], container), bank[:, ::2]
    actual = attnres_selected(inputs, query_bank, ids, eps=.01, scale=.7)
    expected = selected_oracle(inputs, query_bank, ids, eps=.01, scale=.7)
    upstream = torch.randn(width, count, 3, device="cuda", dtype=torch.bfloat16).permute(2, 1, 0)
    gradients = _check(actual, expected, (values, bank), upstream)
    unused = [index for index in range(23) if index not in (0, 3, 7)]
    assert torch.equal(gradients[1][unused], torch.zeros_like(gradients[1][unused]))
    # The existing API accepts one static query.  A genuinely independent
    # selected reference therefore loops over token/slot pairs, not merely K.
    if count <= 2:
        independent = torch.stack([
            torch.stack([attnres(values[:, token, ::2], query_bank[ids[token, slot]],
                                 eps=.01, scale=.7) for slot in range(count)])
            for token in range(3)
        ])
        _check(actual, independent, (values, bank), upstream)
    repeated = torch.autograd.grad(actual, (values, bank), upstream)
    for a, e in zip(repeated, gradients):
        torch.testing.assert_close(a, e, rtol=0, atol=0)


@pytest.mark.parametrize("strategy", ["online", "tiled", "routing"])
@pytest.mark.parametrize("count", [1, 2, 4, 8, 16])
def test_selected_cuda_all_exact_strategy_overrides(strategy, count):
    from attnres import attnres_selected

    torch.manual_seed(9500)
    values = torch.randn(7, 2, 3, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bank = (torch.randn(17, 5, device="cuda", dtype=torch.bfloat16) * .2).requires_grad_()
    ids = torch.arange(6 * count, device="cuda").reshape(2, 3, count) % 7
    actual = attnres_selected(values, bank, ids, strategy=strategy)
    expected = selected_oracle(values, bank, ids)
    _check(actual, expected, (values, bank), torch.randn_like(actual))


@pytest.mark.parametrize("mode", ["dense", "selected"])
@pytest.mark.parametrize("requires", [(True, False), (False, True), (True, True), (False, False)])
def test_cuda_selective_requires_grad(mode, requires):
    from attnres import attnres_multi, attnres_selected

    values = torch.randn(3, 2, 17, device="cuda", dtype=torch.bfloat16, requires_grad=requires[0])
    query = torch.randn(11 if mode == "selected" else 4, 5, device="cuda", dtype=torch.bfloat16,
                        requires_grad=requires[1])
    ids = torch.tensor([[0, 0], [3, 0]], device="cuda")
    if mode == "selected":
        actual, expected = attnres_selected(values, query, ids), selected_oracle(values, query, ids)
    else:
        actual, expected = attnres_multi(values, query), multiquery_oracle(values, query)
    assert actual.requires_grad is any(requires)
    if any(requires):
        parameters = tuple(p for p in (values, query) if p.requires_grad)
        _check(actual, expected, parameters, torch.randn_like(actual))
    else:
        _close(actual, expected)


@pytest.mark.parametrize("sources,scale", [(1, 1.), (5, 0.)])
@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_cuda_single_source_zero_query_or_zero_scale(sources, scale, mode):
    from attnres import attnres_multi, attnres_selected

    values = torch.randn(sources, 3, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    queries = torch.zeros(11 if mode == "selected" else 4, 5, device="cuda",
                          dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[0, 0], [0, 3], [3, 3]], device="cuda")
    if mode == "selected":
        actual = attnres_selected(values, queries, ids, scale=scale)
        expected = selected_oracle(values, queries, ids, scale=scale)
    else:
        actual = attnres_multi(values, queries, scale=scale)
        expected = multiquery_oracle(values, queries, scale=scale)
    _check(actual, expected, (values, queries), torch.randn_like(actual))


@pytest.mark.parametrize("mode,count", [("dense", 1), ("dense", 2), ("dense", 4), ("selected", 2)])
@pytest.mark.parametrize("container", ["packed", "tuple"])
def test_cuda_fullgraph_forward_backward_on_changed_inputs(mode, count, container):
    from attnres import attnres_multi, attnres_selected

    def forward(values, query, ids):
        inputs = _container(values[..., ::2], container)
        if mode == "selected":
            return attnres_selected(inputs, query[:, ::2], ids)
        return attnres_multi(inputs, query[:, ::2], output_layout="token_major")

    compiled = torch.compile(forward, fullgraph=True, dynamic=False)
    for seed in (9600, 9601):
        torch.manual_seed(seed)
        values = torch.randn(5, 3, 34, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        query = torch.randn(11 if mode == "selected" else count, 10,
                            device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ids = torch.tensor([[0, 0], [3, 0], [3, 3]], device="cuda")
        if seed == 9601:
            ids = (ids + 2) % 11
        actual = compiled(values, query, ids)
        inputs = _container(values[..., ::2], container)
        expected = (selected_oracle(inputs, query[:, ::2], ids) if mode == "selected"
                    else multiquery_oracle(inputs, query[:, ::2], output_layout="token_major"))
        _check(actual, expected, (values, query), torch.randn_like(actual))


@pytest.mark.parametrize("mode", ["dense", "selected"])
def test_cuda_graph_capture_source_list_keeps_fresh_pointer_and_selected_id_inputs(mode):
    from attnres import attnres_multi, attnres_selected

    torch.manual_seed(9700)

    def fixture():
        leaves = tuple(torch.randn(3, 34, device="cuda", dtype=torch.bfloat16,
                                   requires_grad=True) for _ in range(3))
        query = torch.randn(11 if mode == "selected" else 4, 10, device="cuda",
                            dtype=torch.bfloat16, requires_grad=True)
        ids = torch.tensor([[0, 0], [3, 0], [3, 3]], device="cuda")
        weight = torch.randn(3, 2 if mode == "selected" else 4, 17, device="cuda",
                             dtype=torch.bfloat16)
        return leaves, query, ids, weight

    def output(args):
        leaves, query, ids, _ = args
        inputs = tuple(x[..., ::2] for x in leaves)
        inputs = (*inputs, inputs[0])
        if mode == "selected":
            return attnres_selected(inputs, query[:, ::2], ids)
        return attnres_multi(inputs, query[:, ::2], output_layout="token_major")

    def reference(args):
        leaves, query, ids, _ = args
        inputs = tuple(x[..., ::2] for x in leaves)
        inputs = (*inputs, inputs[0])
        if mode == "selected":
            return selected_oracle(inputs, query[:, ::2], ids)
        return multiquery_oracle(inputs, query[:, ::2], output_layout="token_major")

    def step(args):
        result = output(args)
        return result, torch.autograd.grad(result, (*args[0], args[1]), args[3])

    # Both sets stay alive: stale pointers cannot pass by allocator address reuse.
    first, second = fixture(), fixture()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(first)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual, gradients = step(first)
    step(second)
    with torch.no_grad():
        for a, b in zip(first[0], second[0]):
            a.copy_(b * .5)
        first[1].copy_(second[1] * .5)
        first[2].copy_((second[2] + 2) % 11)
        first[3].copy_(second[3])
    graph.replay()
    torch.cuda.synchronize()
    expected = reference(first)
    reference_gradients = torch.autograd.grad(expected, (*first[0], first[1]), first[3])
    for a, e in zip((actual, *gradients), (expected, *reference_gradients)):
        _close(a, e)
