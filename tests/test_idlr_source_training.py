"""Native tuple storage, carry aliases and first-order IDLR adjoints on H100."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def literal(history, q, a, b, writers, eps, scale, rms_norm, query_at):
    partial = last = None
    reads = []
    for i, writer in enumerate(writers):
        query = q[i] if query_at is None or i == 0 else query_at(i, last, partial)
        seq = history if i == 0 else history + (partial,)
        if len(seq) == 1:
            y = seq[0]
        else:
            # The independent reference alone is allowed to pack its inputs.
            v = torch.stack(seq).double()
            k = v[..., -q.shape[-1]:]
            if a is not None:
                k = k * a.double()
            if b is not None:
                k = k + b.double()
            if rms_norm:
                k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + eps)
            w = ((k * query.double()).sum(-1) * scale).softmax(0)
            y = (v * w[..., None]).sum(0).bfloat16()
        reads.append(y)
        last = writer(y)
        partial = last if i == 0 else partial + last
    return reads, history + (partial,), last


@pytest.mark.parametrize("s,sites,r,kind,bias,rms,repeated,dynamic", [
    pytest.param(3, 4, 16, "vector", True, True, True, False, id="separate-repeat"),
    pytest.param(1, 4, 16, "scalar", True, False, False, True, id="singleton-callback"),
    pytest.param(5, 8, 19, None, True, False, True, True, id="eight-live-query"),
    pytest.param(12, 4, 128, "scalar", False, True, False, False, id="twelve-fused"),
    pytest.param(16, 8, 19, "vector", False, False, False, False, id="sixteen-masked"),
    pytest.param(2, 4, 16, None, False, True, False, False, id="parameterless-key"),
])
def test_compiled_sources(s, sites, r, kind, bias, rms, repeated, dynamic):
    from attnres._kernels.idlr_block_training import train_source_block

    torch.manual_seed(6189 + s)
    n, d = 64, 2*r + 7
    def rand(shape, dtype, factor):
        return (torch.randn(shape, device="cuda", dtype=dtype)*factor).requires_grad_()
    values = tuple(rand((n, d), torch.bfloat16, .5) for _ in range(s-int(repeated)))
    history = values + (values[0],) if repeated else values
    q = rand((sites, n, r), torch.float32, .15)
    a = rand(() if kind == "scalar" else (r,), torch.float32, .8) if kind else None
    b = rand((r,), torch.float32, .1) if bias else None
    writes = tuple(rand((n, d), torch.bfloat16, .25) for _ in range(sites))
    slopes = rand((sites,), torch.float32, .12)
    eps, scale = 1e-5, .35

    def step(native, hist, q, a, b, writes, slopes):
        reads = []
        def layer(i, x):
            reads.append(x)
            return (writes[i].float() + slopes[i]*x.float()).bfloat16()
        layers = tuple(lambda x, i=i: layer(i, x) for i in range(sites))
        def live(i, last, partial):
            return q[i] + .2*last[..., -2*r:-r].float() + .1*partial[..., -2*r:-r].float()
        callback = live if dynamic else None
        if native:
            new, last = train_source_block(hist, q, a, b, layers, eps, scale, rms_norm=rms, query_at=callback)
        else:
            _, new, last = literal(hist, q, a, b, layers, eps, scale, rms, callback)
        return new, last, tuple(reads)

    args = (history, q, a, b, writes, slopes)
    compiled = torch.compile(step, fullgraph=True, dynamic=False, options={"emulate_precision_casts": True})
    state, last, reads = compiled(True, *args)
    ref_state, ref_last, ref_reads = step(False, *args)
    assert isinstance(state, tuple) and len(state) == s+1
    assert all(v is h for v, h in zip(state[:-1], history, strict=True))
    native_out, oracle_out = (*reads, *state, last), (*ref_reads, *ref_state, ref_last)
    up = tuple(torch.randn_like(x)*.03 for x in native_out)
    for actual, expected in zip(native_out, oracle_out, strict=True):
        torch.testing.assert_close(actual, expected, atol=.008, rtol=.008)
    leaves = (*values, q, *(v for v in (a, b) if v is not None), *writes, slopes)
    # Each read/parameter edge, the new block sum alone, and the full joint loss.
    for selection in (*((i,) for i in range(sites)), (sites+s,), tuple(range(len(up)))):
        def grads(out):
            return torch.autograd.grad(tuple(out[i] for i in selection), leaves,
                                       tuple(up[i] for i in selection), allow_unused=True, retain_graph=True)
        for ga, gb in zip(grads(native_out), grads(oracle_out), strict=True):
            if gb is None:
                assert ga is None or torch.count_nonzero(ga) == 0
            else:
                assert ga is not None
                torch.testing.assert_close(ga, gb, atol=.004, rtol=.02)


def test_scalar_shards():
    from attnres._kernels.idlr_block_training import train_source_block

    torch.manual_seed(1063)
    n, d, r = 2048, 1024, 256
    values = tuple(torch.randn(n, d, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    q = torch.randn(1, n, r, device="cuda")
    gain = torch.tensor(-.75, device="cuda", requires_grad=True)
    bias = torch.zeros(r, device="cuda")
    call = torch.compile(train_source_block, fullgraph=True, dynamic=False)
    _, y = call(values, q, gain, bias, (lambda x: x,), 1e-6, .125)
    up = torch.randn_like(y)
    got, = torch.autograd.grad(y, gain, up)
    precise = gain.detach().double().requires_grad_()
    v = torch.stack(values).double()
    x = v[..., -r:]*precise
    k = x*torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6)
    weights = ((k*q[0].double()).sum(-1)*.125).softmax(0)
    result = (weights[..., None]*v).sum(0)
    expected, = torch.autograd.grad(result, precise, up.double())
    torch.testing.assert_close(got.double(), expected, atol=2e-7, rtol=.002)


def test_distinct_leaves_sharing_storage_and_prefix_traffic():
    from torch.utils._python_dispatch import TorchDispatchMode
    from attnres._kernels.idlr_block_training import train_source_block

    n, d, r = 64, 64, 16
    src = torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    alias = src.detach().requires_grad_()
    third = torch.randn_like(src, requires_grad=True)
    h = (src, alias, third)
    q = torch.randn(4, n, r, device="cuda", requires_grad=True)
    callbacks = (lambda x: x,) * 4

    class NoPrefixBuffers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor):
                assert out.numel() < len(h)*n*d, (func, out.shape)
            return out

    with NoPrefixBuffers():
        state, last = train_source_block(h, q, None, None, callbacks, 1e-6, .125)
        assert all(v is w for v, w in zip(h, state, strict=False))
        seeds = tuple(torch.randn_like(v) for v in h)
        got = torch.autograd.grad((*state[:-1], last), h, (*seeds, torch.ones_like(last)), retain_graph=True)
        common, = torch.autograd.grad(last, src, torch.ones_like(last))
    # Equal source content gives equal read adjoints. Distinct returned-prefix
    # cotangents must still reach the two leaf objects independently.
    torch.testing.assert_close(got[0], common+seeds[0], atol=.02, rtol=.02)
    torch.testing.assert_close(got[1], common+seeds[1], atol=.02, rtol=.02)


@pytest.mark.parametrize("sites,s,repeat,rms", [
    (4, 8, False, True), (4, 1, False, True), (4, 4, True, True),
    (4, 8, True, False), (4, 12, False, True),
    pytest.param(8, 5, False, True, id="eight-separate"),
    pytest.param(8, 1, False, True, id="eight-singleton"),
    pytest.param(8, 6, True, True, id="eight-repeat"),
    pytest.param(8, 8, True, False, id="eight-unnormalized"),
    pytest.param(6, 1, False, True, id="six-singleton-r128"),
    pytest.param(6, 8, True, True, id="six-repeat-r128"),
])
def test_real_shape_history_gradients(sites, s, repeat, rms):
    """A full H100 tile with sparse cotangents has a small, exact FP64 reference."""
    from attnres._kernels.idlr_block_training import train_source_block

    torch.manual_seed(7103)
    n, d, r = 2048, 1024, 128 if sites == 6 else 256
    idx = torch.tensor([0, 32, 511, 1024, 2047], device="cuda")
    def values():
        return torch.randn(n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    unique = tuple(values() for _ in range(s-int(repeat)))
    h = unique + (unique[0],) if repeat else unique
    writes = tuple(values() for _ in range(sites))
    q = (torch.randn(sites, n, r, device="cuda")*.15).requires_grad_()
    a = (1+torch.randn(r, device="cuda")*.1).requires_grad_()
    b = (torch.randn(r, device="cuda")*.02).requires_grad_()

    def forward(history, queries, gain, bias, raw):
        reads = []
        def write(i, x):
            reads.append(x)
            return raw[i]
        callbacks = tuple(lambda x, i=i: write(i, x) for i in range(sites))
        carry, last = train_source_block(history, queries, gain, bias, callbacks, 1e-6, .125, rms_norm=rms)
        return (*reads, carry[-1], last)

    # Each parameterized geometry deliberately specializes this same code object.
    torch._dynamo.reset_code(forward.__code__)
    output = torch.compile(forward, fullgraph=True, dynamic=False)(h, q, a, b, writes)
    def leaf(x): return x.detach().requires_grad_()
    short_unique = tuple(leaf(x[idx]) for x in unique)
    short_h = short_unique + (short_unique[0],) if repeat else short_unique
    short_w = tuple(leaf(x[idx]) for x in writes)
    short_q, short_a, short_b = leaf(q[:, idx]), leaf(a), leaf(b)
    callbacks = tuple(lambda _, w=w: w for w in short_w)
    reads, state, last = literal(short_h, short_q, short_a, short_b, callbacks, 1e-6, .125, rms, None)
    expected = (*reads, state[-1], last)
    cot = tuple(torch.randn_like(x)*.03 for x in expected)
    selected = tuple(x[idx] for x in output)
    for x, ref in zip(selected, expected, strict=True):
        torch.testing.assert_close(x, ref, atol=.008, rtol=.008)
    query_index = len(unique) + sites
    leaves = (*unique, *writes, q, a, b)
    ref_leaves = (*short_unique, *short_w, short_q, short_a, short_b)
    for live in (tuple(range(len(cot))), (2, sites), (sites-1,), (1, sites-2, sites)):
        def grads(outputs, inputs):
            return torch.autograd.grad(tuple(outputs[i] for i in live), inputs,
                                       tuple(cot[i] for i in live), allow_unused=True, retain_graph=True)
        obs, ref = grads(selected, leaves), grads(expected, ref_leaves)
        for i, (x, want) in enumerate(zip(obs, ref, strict=True)):
            if want is None:
                assert x is None or torch.count_nonzero(x)==0
                continue
            assert x is not None
            if i <= query_index:
                dim = 1 if i == query_index else 0
                got = x.index_select(dim, idx)
                assert torch.count_nonzero(x) == torch.count_nonzero(got)
            else:
                got = x
            torch.testing.assert_close(got, want, atol=.004, rtol=.02)
