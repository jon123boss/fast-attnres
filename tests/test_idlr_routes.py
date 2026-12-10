"""Public IDLR route configuration, source timing, projection reuse, and native gradients."""
import pytest
import torch
from torch.nn import functional as F

from attnres import IDLRBlock, IDLRRoute, IDLRState, attnres_routed

R, D, B = 3, 8, 4


def test_route_parameters_and_default_checkpoint():
    legacy = IDLRBlock(R, B, vector_gain=True, shared_bias=True)
    explicit = IDLRBlock(R, B, query=IDLRRoute(source="boundary", gain="vector"),
                         key=IDLRRoute(source="value"), shared_bias=True)
    expected = {"query_gain": (B, R), "query_bias": (1, R), "key_gain": (), "key_bias": (R,)}
    assert {k: tuple(v.shape) for k, v in legacy.state_dict().items()} == expected
    assert legacy.query_bias.requires_grad
    assert torch.count_nonzero(legacy.query_bias) == 0
    assert torch.count_nonzero(legacy.key_bias) == 0
    with torch.no_grad():
        legacy.query_bias.fill_(0.25)
        legacy.key_bias.fill_(-0.5)
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    torch.testing.assert_close(explicit.query_bias, legacy.query_bias)
    torch.testing.assert_close(explicit.key_bias, legacy.key_bias)
    explicit.reset_parameters()
    assert torch.count_nonzero(explicit.query_bias) == 0
    assert torch.count_nonzero(explicit.key_bias) == 0
    disabled = IDLRRoute(gain=None, bias=False)
    assert not list(IDLRBlock(R, B, query=disabled, key=disabled).parameters())
    static = IDLRBlock(R, query=IDLRRoute(source="static"), key=disabled)
    assert set(static.state_dict()) == {"query_bias"}
    assert torch.count_nonzero(static.query_bias) == 0
    for source in ("boundary", "latest", "static"):
        with pytest.raises(ValueError, match="query-only"):
            IDLRBlock(R, key=IDLRRoute(source=source))
    with pytest.raises(ValueError, match="project"):
        IDLRRoute(source="static", project_from=D)
    with pytest.raises(ValueError, match="project_from"):
        IDLRRoute(project_from=0)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA BF16 kernels"))])
def device(request, monkeypatch):
    if request.param == "cpu":
        # Exercise the production scheduling loop with the low-level CPU reference.
        monkeypatch.setattr(IDLRBlock, "_validate_inputs", lambda *args: None)
        def reference(*args, **kwargs):
            return attnres_routed(*args, **{**kwargs, "backend": "reference"})
        monkeypatch.setattr("attnres.idlr.attnres_routed", reference)
    return request.param


def reference(block, h, boundary, layers, mode):
    rank = block.rank
    completed = list(h.unbind())
    writes = []
    partial = None
    for i, layer in enumerate(layers):
        sources = completed + (writes if mode == "full" else ([] if partial is None else [partial]))
        if block.query_source == "static":
            q = torch.zeros_like(boundary[..., :rank], dtype=torch.float64)
        else:
            z = (boundary if block.query_source == "boundary" or (block.query_source == "latest" and not i)
                 else writes[-1] if block.query_source == "latest" else sources[-1])
            q = (z[..., -2*rank:-rank].double() if block.query_projection is None else
                 F.linear(z.double(), block.query_projection.double()))
        if block.query_gain is not None:
            q = q * block.query_gain[i % len(block.query_gain)].double()
        if block.query_bias is not None:
            q = q + block.query_bias[i % len(block.query_bias)].double()
        if block.query.rms_norm:
            q = F.rms_norm(q, (rank,), eps=block.eps)
        v = torch.stack(sources).double()
        k = (v[..., -rank:] if block.key_projection is None else F.linear(v, block.key_projection.double()))
        if block.key_gain is not None:
            k = k * block.key_gain.double()
        if block.key_bias is not None:
            k = k + block.key_bias.double()
        if block.key.rms_norm:
            k = F.rms_norm(k, (rank,), eps=block.eps)
        weight = ((k*q).sum(-1)*block.scale).softmax(0)
        x = (weight[..., None]*v).sum(0).to(h.dtype)
        last = layer(x)
        writes.append(last)
        partial = last if partial is None else partial + last
    return torch.cat((h, partial[None] if mode == "block" else torch.stack(writes))), last


@pytest.mark.parametrize("q,k,mode", [
    (IDLRRoute("latest", "vector", project_from=D), IDLRRoute(project_from=D, gain=None), "block"),
    (IDLRRoute("value", None, False, False), IDLRRoute(gain="vector", rms_norm=False), "block"),
    (IDLRRoute("value", project_from=D), IDLRRoute(bias=False), "full"),
    (IDLRRoute("boundary", None, project_from=D), IDLRRoute(project_from=D, rms_norm=False), "full"),
    (IDLRRoute("static", rms_norm=False), IDLRRoute(gain=None, bias=False), "block"),
])
def test_direct_schedule_and_all_gradients(device, monkeypatch, q, k, mode):
    torch.manual_seed(237)
    block = IDLRBlock(R, B, query=q, key=k, shared_gain=True, eps=1e-4, scale=.25).to(device)
    with torch.no_grad():
        for param in block.parameters():
            param.uniform_(.1, .6)
    opts = dict(device=device, dtype=torch.bfloat16, requires_grad=True)
    h = torch.randn(3, 2, D, **opts)
    boundary = torch.randn(2, D, **opts)
    w = torch.randn(B, 2, D, **opts)
    layers = tuple(lambda x, i=i: .125*x + w[i] for i in range(B))
    projections = []
    project = block._project
    def record(value, matrix):
        projections.append((matrix is block.key_projection, value.shape))
        return project(value, matrix)
    monkeypatch.setattr(block, "_project", record)
    result = block.step(IDLRState(h, boundary), layers, history_mode=mode, strategy="direct")
    expected = reference(block, h, boundary, layers, mode)
    for x, y in zip(result, expected):
        torch.testing.assert_close(x, y, rtol=.01, atol=.008)
    if block.key_projection is not None:
        assert [shape for is_key, shape in projections if is_key] == [h.shape] + [boundary.shape]*(B-1)
    if q.source == "boundary" and q.project_from is not None:
        assert sum(not is_key for is_key, _ in projections) == 1
    leaves = (h, boundary, w, *block.parameters())
    ups = tuple(torch.randn_like(x) for x in result)
    ga = torch.autograd.grad(result, leaves, ups, allow_unused=True)
    gb = torch.autograd.grad(expected, leaves, ups, allow_unused=True)
    for a, b in zip(ga, gb):
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b, rtol=.04, atol=.025)


@pytest.mark.parametrize("source,mode", [("boundary","block"), ("static","full")])
def test_grouped_projected_prefix(device, source, mode):
    torch.manual_seed(942)
    block = IDLRBlock(R, B, query=IDLRRoute(source, None),
                      key=IDLRRoute(gain=None, bias=False, rms_norm=False, project_from=D),
                      scale=.25).to(device).eval()
    h = torch.randn(3, 2, 4, D, device=device, dtype=torch.bfloat16)
    z = torch.randn_like(h[0])
    w = torch.randn(B, *z.shape, device=device, dtype=z.dtype)
    direct_reads, cached_reads = [], []
    def layers(saved):
        def apply(x, i):
            saved.append(x)
            return w[i] + .25*x
        return [lambda x, i=i: apply(x, i) for i in range(B)]
    with torch.inference_mode():
        direct = block(h,z,layers(direct_reads),history_mode=mode,strategy="direct")
        grouped = block(h,z,layers(cached_reads),history_mode=mode,strategy="two_phase")
        for x,y in zip((*direct_reads,*direct),(*cached_reads,*grouped)):
            torch.testing.assert_close(x,y,rtol=.015,atol=.008)
        for causal in ("latest", "value"):
            other = IDLRBlock(R, query=IDLRRoute(causal)).to(device).eval()
            with pytest.raises(ValueError,match="boundary or static"):
                other.prepare(h,z)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="H100 compiled training")
@pytest.mark.parametrize("source", ["boundary", "static", "latest", "value"])
def test_compiled_config_training(source, monkeypatch):
    if not torch.cuda.get_device_name().startswith("NVIDIA H100"):
        pytest.skip("fused H100 dispatch")
    rank, width = 8, 16
    torch.manual_seed(8519)
    block = IDLRBlock(rank,4,query=IDLRRoute(source, None, project_from=None if source=="static" else width),
                      key=IDLRRoute(gain=None,bias=False,rms_norm=False),scale=.2).cuda()
    opts=dict(device="cuda",dtype=torch.bfloat16,requires_grad=True)
    h=torch.randn(2,64,width,**opts)
    z=torch.randn_like(h[0],requires_grad=True)
    w=torch.randn(4,*z.shape,**opts)
    layers=[lambda x,i=i: .125*x+w[i] for i in range(4)]
    expected=reference(block,h,z,layers,"block")
    def ordinary_read(*args,**kwargs):
        raise AssertionError("eligible compiled training selected the ordinary read")
    monkeypatch.setattr("attnres.idlr.attnres_routed",ordinary_read)
    def call(h,z):
        return block(h,z,layers)
    actual=torch.compile(call,fullgraph=True,options={"emulate_precision_casts":True})(h,z)
    for a,b in zip(actual,expected):
        torch.testing.assert_close(a,b,rtol=.012,atol=.009)
    inputs=(h,z,w,*block.parameters())
    ups=tuple(torch.randn_like(x)*.1 for x in actual)
    a=torch.autograd.grad(actual,inputs,ups,allow_unused=True)
    b=torch.autograd.grad(expected,inputs,ups,allow_unused=True)
    for x,y in zip(a,b):
        if y is None:
            assert x is None or torch.count_nonzero(x)==0
        else:
            torch.testing.assert_close(x,y,rtol=.03,atol=.007)


@pytest.mark.parametrize("width,rank,sources,eligible", [
    (1536, 384, 8, True),
    (381, 77, 3, True),
    (2048, 384, 16, True),
    (2049, 384, 16, False),
    (4096, 384, 8, True),
    (4097, 384, 8, False),
    (1536, 1537, 8, False),
    (1536, 384, 17, False),
    (0, 1, 1, False),
])
def test_packed_training_tile_capacity(width, rank, sources, eligible):
    from attnres._sources import supports_source_block

    assert supports_source_block(width, rank, sources) == eligible


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="H100 compiled training")
@pytest.mark.parametrize("source,s,n,d,r,reads", [
    ("boundary", 8, 65, 1536, 384, 6),
    ("boundary", 3, 17, 381, 77, 11),
    ("boundary", 1, 13, 193, 37, 5),
    ("boundary", 3, 19, 181, 37, 4),
    ("value", 3, 31, 387, 77, 6),
    ("latest", 3, 29, 667, 127, 6),
])
def test_compiled_general_packed_training(monkeypatch, source, s, n, d, r, reads):
    if not torch.cuda.get_device_name().startswith("NVIDIA H100"):
        pytest.skip("fused H100 dispatch")

    torch.manual_seed(8521)
    block = IDLRBlock(r, reads, query=IDLRRoute(source, gain="vector"), scale=r**-0.5).cuda()
    with torch.no_grad():
        block.query_gain.fill_(0.4)
        block.query_bias.uniform_(-0.1, 0.1)
    opts = dict(device="cuda", dtype=torch.bfloat16)

    def leaf(*shape):
        return (torch.randn(*shape, **opts) * 0.25).requires_grad_()

    first = leaf(n, d)
    other = leaf(s - 1, n, d)
    # Reuse an upstream leaf in two packed rows when the block has at least two.
    entries = (*other.unbind(), first, first) if s > 1 else (first,)
    packed = torch.stack(entries[-s:])
    boundary = leaf(n, d)
    offsets = leaf(reads, n, d)
    layers = tuple(lambda x, i=i: 0.25 * x + offsets[i] for i in range(reads))
    expected = reference(block, packed, boundary, layers, "block")

    def ordinary_read(*args, **kwargs):
        raise AssertionError("eligible packed block fell back to ordinary reads")

    monkeypatch.setattr("attnres.idlr.attnres_routed", ordinary_read)

    def call(history, boundary):
        return block(history, boundary, layers)

    actual = torch.compile(call, fullgraph=True, dynamic=False,
                           options={"emulate_precision_casts": True})(packed, boundary)
    assert isinstance(actual[0], torch.Tensor)
    torch.testing.assert_close(actual[0][:-1], packed, atol=0, rtol=0)
    upstream = tuple(leaf(*out.shape).detach() for out in actual)
    carry = torch.cat((upstream[0][:-1], torch.zeros_like(upstream[0][-1:])))
    (dcarry,) = torch.autograd.grad(actual[0], packed, carry, retain_graph=True)
    torch.testing.assert_close(dcarry, carry[:-1], atol=0, rtol=0)

    inputs = (packed, first, boundary, offsets, *block.parameters())
    got = torch.autograd.grad(actual, inputs, upstream, retain_graph=True, allow_unused=True)
    want = torch.autograd.grad(expected, inputs, upstream, allow_unused=True)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0.015, atol=0.012)
    for a, b in zip(got, want, strict=True):
        if b is None:
            assert a is None or torch.count_nonzero(a) == 0
        else:
            torch.testing.assert_close(a, b, rtol=0.05, atol=0.012)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled CUDA projected keys")
@pytest.mark.parametrize("mode", ["block", "full"])
def test_compiled_projected_keys_use_the_ordinary_read(monkeypatch, mode):
    from attnres._kernels import idlr_block_training

    def fused(*args, **kwargs):
        raise AssertionError("projected keys selected the value-tail trainer")
    monkeypatch.setattr(idlr_block_training, "train_block", fused)
    rank, width = 8, 16
    torch.manual_seed(6239)
    block = IDLRBlock(rank, 4, query=IDLRRoute("boundary", gain=None, project_from=width),
                      key=IDLRRoute(gain="vector", project_from=width), scale=.2).cuda()
    opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = torch.randn(2, 64, width, **opts)
    z = torch.randn_like(h[0], requires_grad=True)
    w = torch.randn(4, *z.shape, **opts)
    layers = [lambda x, i=i: .125*x + w[i] for i in range(4)]
    expected = reference(block, h, z, layers, mode)
    def call(history, boundary):
        return block(history, boundary, layers, history_mode=mode)
    actual = torch.compile(call, fullgraph=True, options={"emulate_precision_casts": True})(h,z)
    leaves = (h,z,w,*block.parameters())
    ups = tuple(torch.randn_like(x)*.1 for x in actual)
    ga = torch.autograd.grad(actual, leaves, ups)
    gb = torch.autograd.grad(expected, leaves, ups)
    for x,y in zip((*actual,*ga), (*expected,*gb)):
        torch.testing.assert_close(x,y,rtol=.035,atol=.008)


@pytest.mark.parametrize("mode,projection", [("block", None), ("full", D)])
def test_unnormalized_common_key_bias_cancels(device, mode, projection):
    torch.manual_seed(742)
    block = IDLRBlock(R, B, query=IDLRRoute("boundary", None, False, False),
                      key=IDLRRoute(gain="vector", rms_norm=False, project_from=projection),
                      scale=.25).to(device)
    h = torch.randn(3, 2, D, device=device, dtype=torch.bfloat16)
    z = torch.randn_like(h[0])
    offsets = torch.randn(B, *z.shape, device=device, dtype=z.dtype)
    layers = [lambda x, i=i: .5*x + offsets[i] for i in range(B)]
    with torch.no_grad():
        block.key_bias.copy_(torch.tensor([1e30,-1e30,1e30], device=device))
    direct = block(h,z,layers,history_mode=mode,strategy="direct")
    db, = torch.autograd.grad(direct[1].float().sum(), block.key_bias)
    assert torch.equal(db, torch.zeros_like(db))
    with torch.inference_mode():
        block.eval()
        big = block(h,z,layers,history_mode=mode,strategy="two_phase")
        mass = block.prepare(h,z).logsumexp
        block.key_bias.zero_()
        zero = block(h,z,layers,history_mode=mode,strategy="direct")
        zero_group = block(h,z,layers,history_mode=mode,strategy="two_phase")
        assert torch.equal(mass, block.prepare(h,z).logsumexp)
        for a,b,c,d in zip(direct,big,zero,zero_group):
            torch.testing.assert_close(a,c,rtol=0,atol=0)
            torch.testing.assert_close(b,d,rtol=0,atol=0)
            torch.testing.assert_close(a,b,rtol=.015,atol=.008)


@torch.inference_mode()
def test_unnormalized_nonfinite_bias_in_prefix_and_suffix(device):
    block = IDLRBlock(R, 2, query=IDLRRoute(gain=None),
                      key=IDLRRoute(rms_norm=False)).to(device).eval()
    history = torch.arange(2*D, device=device, dtype=torch.bfloat16).reshape(2, 1, D)
    boundary = history[0]
    for sources in (1, 2):
        h = history[:sources]
        for nonfinite in (float("nan"), float("inf"), -float("inf")):
            block.key_bias.zero_()
            finite_prefix = block.prepare(h, boundary)
            block.key_bias[0] = nonfinite
            prefix = block.prepare(h, boundary)
            assert prefix.logsumexp.isnan().all()
            # A finite prefix isolates the nonfinite contribution of the local scorer.
            assert block.read(finite_prefix, 1, partial=boundary).isnan().all()
            direct_reads = []
            def writer(value):
                direct_reads.append(value)
                return boundary
            block(h, boundary, (writer, writer), strategy="direct")
            first = block.read(prefix, 0)
            if sources == 1:
                assert torch.equal(first, h[0])
            else:
                assert first.isnan().all()
            torch.testing.assert_close(first, direct_reads[0], equal_nan=True)
            last = block.read(prefix, 1, writes=boundary.unsqueeze(0))
            assert last.isnan().all() and direct_reads[1].isnan().all()


@pytest.mark.parametrize("bias_mode", ["absent", "zero", "learned"])
def test_scalar_query_gain_matches_fp64(bias_mode):
    torch.manual_seed(71)
    rank, d = 64, 128
    router = IDLRBlock(rank, 4, query=IDLRRoute(gain="scalar", bias=bias_mode != "absent"))
    with torch.no_grad():
        router.query_gain.copy_(torch.tensor([[0.], [1.], [-.75], [.01]]))
        if bias_mode == "learned":
            router.query_bias.normal_(std=0.02)
    z = torch.randn(64, d, dtype=torch.bfloat16)
    actual = router._query_features(z)
    cotangent = torch.randn_like(actual)
    observed, = torch.autograd.grad(actual, router.query_gain, cotangent)

    a = router.query_gain.detach().double().requires_grad_()
    x = z[:, -2*rank:-rank].double() * a[:, None, :]
    if router.query_bias is not None:
        x = x + router.query_bias.detach().double()[:, None, :]
    expected, = torch.autograd.grad(F.rms_norm(x, (rank,), eps=router.eps), a, cotangent.double())
    torch.testing.assert_close(observed.double(), expected, atol=2e-7, rtol=.002)


@pytest.mark.parametrize("mode", ["block", "full"])
@pytest.mark.parametrize("source", ["boundary", "latest", "value", "static"])
def test_source_lists_preserve_history_and_gradients(device, mode, source):
    from attnres import IDLRState

    torch.manual_seed(15943)
    width = 32
    router = IDLRBlock(8, 4, query=IDLRRoute(source, gain="vector"),
                       key=IDLRRoute(gain="scalar", project_from=width), scale=.2).to(device)
    with torch.no_grad():
        if router.query_gain is not None:
            router.query_gain.normal_()
    first, second, boundary = [
        torch.randn(3, width, device=device, dtype=torch.bfloat16).requires_grad_() for _ in range(3)
    ]
    assert IDLRState.from_embedding(first, storage="list").history[0] is first
    values = [first, second, first]
    offsets = torch.randn(4, 3, width, device=device, dtype=torch.bfloat16)
    writers = tuple(lambda x, i=i: .125*x + offsets[i] for i in range(4))
    expected = router.step(IDLRState(torch.stack(values), boundary), writers,
                           history_mode=mode, strategy="direct")
    actual = router.step(IDLRState(values, boundary), writers,
                         history_mode=mode, strategy="direct")
    assert isinstance(actual.history, tuple) and all(x is y for x, y in zip(values, actual.history))
    leaves = [first, second, boundary, *router.parameters()]
    grads = []
    for history, last in ((expected.history, expected.boundary_write),
                          (torch.stack(actual.history), actual.boundary_write)):
        torch.testing.assert_close(history, expected.history, atol=.012, rtol=.015)
        grads.append(torch.autograd.grad((history, last), leaves,
                                         (torch.ones_like(history), torch.ones_like(last)), allow_unused=True))
    for a, b in zip(*grads):
        if a is None or b is None:
            assert a is b
        else:
            torch.testing.assert_close(a, b, atol=.035, rtol=.04)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA group prefix kernel")
@pytest.mark.parametrize("tokens", [1, 64])
@pytest.mark.parametrize("mode", ["block", "full"])
def test_two_phase_source_list(tokens, mode):
    torch.manual_seed(4933)
    rng = dict(device="cuda", dtype=torch.bfloat16)
    values = [torch.randn(tokens, 128, **rng) for _ in range(3)]
    router = IDLRBlock(32, 4, vector_gain=True, vector_key_gain=True, scale=.125).cuda().eval()
    with torch.inference_mode():
        router.query_gain.normal_(0., .1)
        args = (values[-1], (torch.tanh,)*4)
        packed, end = router(torch.stack(values), *args, history_mode=mode, strategy="two_phase")
        def run(seq):
            return router(seq, *args, history_mode=mode, strategy="two_phase")
        fn = torch.compile(run, fullgraph=True) if tokens == 1 else run
        seq, last = fn(tuple(values))
        assert all(x is y for x, y in zip(values, seq))
        torch.testing.assert_close(torch.stack(seq), packed, atol=.01, rtol=.02)
        torch.testing.assert_close(last, end, atol=.01, rtol=.02)
