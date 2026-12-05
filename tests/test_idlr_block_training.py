"""Check the packed read's value, routing and carried-history adjoints against FP64."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 kernel")
@pytest.mark.parametrize("sources,partial,scalar", [(2, True, False), (3, False, False), (5, True, True)])
@pytest.mark.parametrize("strength", [0.1, 2.0])
def test_block_read(sources, partial, scalar, strength):
    from attnres._kernels.idlr_block_training import BlockRead

    torch.manual_seed(4900 + sources)
    n, d, r = 64, 256, 32
    values = [
        torch.randn(n, d, device="cuda", dtype=torch.bfloat16).requires_grad_()
        for _ in range(sources)
    ]
    query = (torch.randn(n, r, device="cuda") * strength).requires_grad_()
    gain = torch.randn(() if scalar else (r,), device="cuda").requires_grad_()
    bias = torch.randn(r, device="cuda").requires_grad_()
    eps, scale = 1e-5, 0.57
    h = torch.stack(values[:-1] if partial else values)
    apply = BlockRead.apply
    compiled = sources == 2 and strength == .1
    if compiled:
        apply = torch.compile(apply, fullgraph=True, dynamic=False)
    mixed, carried, _ = apply(h, values[-1] if partial else None, None, query,
                              gain.expand(n, r), bias.expand(n, r), eps, scale)
    assert carried.data_ptr() == h.data_ptr()
    v = torch.stack(values).double()
    x = gain.double() * v[..., -r:] + bias.double()
    k = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    weights = ((k * query.double()).sum(-1) * scale).softmax(0)
    expected = (weights.unsqueeze(-1) * v).sum(0).to(torch.bfloat16)
    up = torch.randn_like(expected)
    leaves = (*values, query, gain, bias)
    ga = torch.autograd.grad(mixed, leaves, up, retain_graph=True)
    gb = torch.autograd.grad(expected, leaves, up)
    torch.testing.assert_close(mixed, expected, rtol=0.008, atol=1e-5)
    for actual, reference in zip(ga, gb, strict=True):
        if actual.dtype == torch.bfloat16:
            torch.testing.assert_close(actual, reference, rtol=0.008, atol=2e-4)
        else:
            torch.testing.assert_close(actual, reference, rtol=0.001, atol=6e-4)

    only_carry = torch.randn_like(carried)
    gh, gq = torch.autograd.grad(carried, (h, query), only_carry, allow_unused=True)
    torch.testing.assert_close(gh, only_carry, atol=0, rtol=0)
    if compiled and gq is not None:
        # AOTAutograd can materialize the unused query adjoint for an alias output.
        torch.testing.assert_close(gq, torch.zeros_like(query), atol=0, rtol=0)
    else:
        assert gq is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 kernel")
def test_fused_partial_sum_preserves_writes_and_both_gradient_paths():
    from attnres._kernels.idlr_block_training import BlockRead

    torch.manual_seed(6193)
    n, d, r = 64, 320, 128
    options = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = torch.randn(3, n, d, **options)
    prior, last = (torch.randn(n, d, **options) for _ in range(2))
    q = (torch.randn(n, r, device="cuda") * 0.1).requires_grad_()
    a = torch.ones(r, device="cuda", requires_grad=True)
    b = torch.zeros_like(a, requires_grad=True)
    coeffs = (q, a.expand(n, r), b.expand(n, r), 1e-6, 1.0)
    mixed, carry, total = BlockRead.apply(h, prior, last, *coeffs)
    expected_total = prior + last
    baseline, baseline_carry, _ = BlockRead.apply(h, expected_total, None, *coeffs)
    torch.testing.assert_close(total, expected_total, atol=0, rtol=0)
    torch.testing.assert_close(mixed, baseline, atol=0, rtol=0)
    upstream = tuple(torch.randn_like(x) for x in (mixed, carry, total))
    leaves = h, prior, last, q, a, b
    got = torch.autograd.grad((mixed, carry, total), leaves, upstream, retain_graph=True)
    expected = torch.autograd.grad((baseline, baseline_carry, expected_total), leaves, upstream)
    for x, ref in zip(got, expected, strict=True):
        # The fused partial backward can add the carry before its BF16 store.
        torch.testing.assert_close(x, ref, atol=.016, rtol=.008)
    left, right = torch.autograd.grad(total, (prior, last), upstream[2])
    for grad in (left, right):
        torch.testing.assert_close(grad, upstream[2], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 kernel")
def test_large_history_read_omits_unused_gradient_link():
    from attnres._kernels.idlr_block_training import BlockRead

    s, n, d, r = 5, 4096, 1024, 64
    history = torch.zeros((s, n, d), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    q = torch.ones((n, r), device="cuda")
    gain = torch.ones(r, device="cuda").expand_as(q)
    bias = torch.zeros(r, device="cuda").expand_as(q)
    mixed, carry, partial = BlockRead.apply(history, None, None, q, gain, bias, 1e-6, 1.)
    assert carry is None and partial is None
    (grad,) = torch.autograd.grad(mixed, history, torch.ones_like(mixed))
    torch.testing.assert_close(grad, torch.full_like(grad, 1 / s), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 kernel")
@pytest.mark.parametrize("gain_kind", [None, "scalar", "vector"])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("rms_norm", [False, True])
def test_optional_key_terms_match_literal_gradients(gain_kind, use_bias, rms_norm):
    from attnres._kernels.idlr_block_training import train_block

    torch.manual_seed(8027)
    n, d, r = 64, 32, 8
    h = torch.randn(3, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(4, n, r, device="cuda", requires_grad=True)
    a = (torch.randn((r,) if gain_kind == "vector" else (), device="cuda", requires_grad=True)
         if gain_kind else None)
    b = torch.randn(r, device="cuda", requires_grad=True) if use_bias else None
    reads = []
    writes = [torch.randn_like(h[0], requires_grad=True) for _ in range(4)]

    def writer(i, x):
        reads.append(x)
        return writes[i]

    callbacks = tuple(lambda x, i=i: writer(i, x) for i in range(4))
    state = train_block(h, q, a, b, callbacks, 1e-6, .25, rms_norm=rms_norm)
    actual = (*reads, *state)
    expected = []
    partial = None
    for i, write in enumerate(writes):
        sources = h if partial is None else torch.cat((h, partial.unsqueeze(0)))
        values = sources.double()
        key = values[..., -r:]
        if a is not None:
            key = key * a.double()
        if b is not None:
            key = key + b.double()
        if rms_norm:
            key = key * (key.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        probs = ((key*q[i].double()).sum(-1)*.25).softmax(0)
        expected.append((values*probs.unsqueeze(-1)).sum(0).bfloat16())
        partial = write if partial is None else partial + write
    expected.extend((torch.cat((h, partial.unsqueeze(0))), writes[-1]))
    leaves = tuple(v for v in (h, q, a, b, *writes) if v is not None)
    upstream = tuple(torch.randn_like(x)*.05 for x in actual)
    for out, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(out, ref, atol=.008, rtol=.008)
    ga = torch.autograd.grad(actual, leaves, upstream)
    gb = torch.autograd.grad(expected, leaves, upstream)
    for grad, ref in zip(ga, gb, strict=True):
        torch.testing.assert_close(grad, ref, atol=.004, rtol=.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 kernel")
@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_unnormalized_common_key_bias(bad):
    from attnres._kernels.idlr_block_training import train_block

    h = torch.randn(2, 64, 32, device="cuda", dtype=torch.bfloat16)
    q = torch.ones(1, 64, 8, device="cuda")
    bias = torch.zeros(8, device="cuda")
    bias[0] = bad
    _, mixed = train_block(h, q, None, bias, (lambda x: x,), 1e-6, 1., rms_norm=False)
    assert mixed.isnan().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 kernel")
@pytest.mark.parametrize("initial_gain", [0., 1., -.75])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("shape", [(64, 128, 64), (2048, 1024, 256)])
def test_scalar_normalized_key_gain_matches_fp64(initial_gain, with_bias, shape):
    from attnres._kernels.idlr_block_training import train_block

    torch.manual_seed(41672)
    n, d, rank = shape
    h = torch.randn(3, n, d, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(1, n, rank, device="cuda")
    gain = torch.tensor(initial_gain, device="cuda", requires_grad=True)
    bias = torch.zeros(rank, device="cuda") if with_bias else None
    up = torch.randn_like(h[0])
    _, actual = train_block(h, q, gain, bias, (lambda x: x,), 1e-6, .125)
    grad, = torch.autograd.grad(actual, gain, up)

    precise = gain.detach().double().requires_grad_()
    x = h[..., -rank:].double()*precise
    k = x*(x.square().mean(-1, keepdim=True)+1e-6).rsqrt()
    weights = ((k*q.double()).sum(-1)*.125).softmax(0)
    result = (weights[..., None]*h.double()).sum(0)
    expected, = torch.autograd.grad(result, precise, up.double())
    torch.testing.assert_close(grad.double(), expected, atol=2e-7, rtol=.002)
