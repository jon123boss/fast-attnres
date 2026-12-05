"""Causal boundary and gradient checks through IDLRBlock.forward."""
import pytest
import torch

from attnres import IDLRBlock, IDLRState


def direct_block(router, history, boundary, layers, mode):
    rank=router.rank
    z=boundary.double()[..., -2*rank:-rank]
    # Flatten non-feature axes in the same order as the caller.
    z=z.reshape(-1,rank)
    qs=router.query_gain.double()[:,None,:]*z+router.query_bias.double()[:,None,:]
    qs=qs*torch.rsqrt(qs.square().mean(-1,keepdim=True)+router.eps)
    qs=qs.expand(router.reads,-1,-1)
    fresh=[]
    partial=None
    # Reuse the BF16 source views so reader adjoints meet at the same cast boundary.
    completed = list(history.unbind())
    for i,layer in enumerate(layers):
        values=list(completed)
        if i:
            values.extend([partial] if mode=="block" else fresh)
        if len(values) == 1:
            value=values[0]
        else:
            v=torch.stack(values).double()
            k=router.key_gain.double()*v[..., -rank:]+router.key_bias.double()
            k=k*torch.rsqrt(k.square().mean(-1,keepdim=True)+router.eps)
            q=qs[i].reshape_as(k[0])
            p=((k*q).sum(-1)*router.scale).softmax(0)
            value=(v*p[...,None]).sum(0).to(history.dtype)
        output=layer(value)
        fresh.append(output)
        partial=output if i==0 else partial+output
    return torch.cat((history,partial.unsqueeze(0) if mode=="block" else torch.stack(fresh))),fresh[-1]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA BF16 kernels")
@pytest.mark.parametrize("reads,mode,scalar,training",[
    (4,"block",True,True),(8,"full",False,True),(4,"block",False,False),(8,"full",True,False)])
def test_boundary_caller(reads,mode,scalar,training):
    torch.manual_seed(961)
    rank=reads
    # Make rank equal to reader count to catch per-reader/shared-vector ambiguity.
    router=IDLRBlock(rank,reads,vector_gain=not scalar,vector_key_gain=not scalar).cuda().train(training)
    assert torch.count_nonzero(router.query_gain)==0
    with torch.no_grad():
        router.key_gain.copy_(torch.rand_like(router.key_gain)+.5)
        router.key_bias.normal_(0,.1)
        if not training: router.query_gain.normal_(.3,.2)
    h=torch.randn(1,2,3,2*rank,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    shifts=torch.randn(2*reads,2*rank,device="cuda",dtype=torch.bfloat16)*.2
    def run(direct):
        state = IDLRState(h, h[0])
        for group in range(2):
            layers=[lambda x, j=group*reads+i: (.2*x+shifts[j]).tanh() for i in range(reads)]
            if direct:
                state = IDLRState(*direct(router, *state, layers, mode))
            else:
                state = router.step(state, layers, history_mode=mode, strategy="two_phase")
        return state
    with torch.set_grad_enabled(training):
        actual=run(False)
        reference=run(direct_block)
        for x,y in zip(actual,reference):
            torch.testing.assert_close(x,y,rtol=.015,atol=.01)
        if training:
            upstream=tuple(torch.randn_like(x) for x in actual)
            leaves=(h,*router.parameters())
            grad=torch.autograd.grad(actual,leaves,upstream)
            expected=torch.autograd.grad(reference,leaves,upstream)
            assert torch.count_nonzero(grad[1])>0
            for x,y in zip(grad,expected,strict=True):
                torch.testing.assert_close(x,y,atol=.05,rtol=.05)


def test_training_stays_direct_before_and_after_eval(monkeypatch):
    router = IDLRBlock(4, 2)
    def reject_two_phase(*args):
        pytest.fail("training used a two-phase history")

    monkeypatch.setattr(router, "prepare", reject_two_phase)
    # CPU validation fires inside the selected direct path before a kernel launch.
    history = torch.empty(1, 1, 8, dtype=torch.bfloat16)
    for training, grad_enabled in [(True, False), (True, True), (False, True)]:
        router.train(training)
        with torch.set_grad_enabled(grad_enabled), pytest.raises(ValueError, match="CUDA bfloat16"):
            router(history, history[0], [lambda x: x]*2, strategy="two_phase")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA BF16 kernels")
def test_shared_scalar_across_groups_and_independent_static_queries():
    torch.manual_seed(443)
    rank, reads = 5, 9
    groups = [IDLRBlock(rank, reads, shared_gain=True).cuda() for _ in range(2)]
    groups[1].query_gain = groups[0].query_gain
    with torch.no_grad():
        groups[0].query_gain.fill_(.4)
    history = torch.randn(3, 2, 11, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    boundary = torch.randn_like(history[0], requires_grad=True)
    layers = [lambda x: .125*x for _ in range(reads)]

    def run(reference):
        h, z = history, boundary
        for router in groups:
            h, z = (direct_block(router,h,z,layers,"block") if reference
                    else router(h,z,layers,strategy="auto"))
        return h, z

    actual, expected = run(False), run(True)
    for x, y in zip(actual,expected,strict=True):
        torch.testing.assert_close(x,y,atol=.007,rtol=.01)
    inputs = (history, boundary, groups[0].query_gain, groups[0].query_bias, groups[1].query_bias)
    upstream = tuple(torch.randn_like(x)*.02 for x in actual)
    grad = torch.autograd.grad(actual,inputs,upstream)
    ref = torch.autograd.grad(expected,inputs,upstream)
    for x, y in zip(grad,ref,strict=True):
        torch.testing.assert_close(x,y,atol=.01,rtol=.025)
    assert grad[2].abs().sum() > 0
    with torch.inference_mode():
        group = groups[0].eval().prepare(history,boundary)
        raw = boundary.float()[..., -2*rank:-rank]
        query = .4*raw + groups[0].query_bias[:,None,:]
        expected = query * (query.square().mean(-1,keepdim=True)+groups[0].eps).rsqrt()
        torch.testing.assert_close(group.queries,expected)


@pytest.mark.parametrize("history_mode", ["block", "full"])
def test_state_carries_history_and_last_raw_write(history_mode, monkeypatch):
    # Deterministic CPU reads exercise the real block loop and its autograd edges.
    # Each nontrivial read uses the last available source plus the boundary feature.
    def queries(self, history, boundary):
        return boundary[..., :1].reshape(1, -1, 1)

    def read(sources, *, query_input, **options):
        return sources[-1] + query_input

    monkeypatch.setattr(IDLRBlock, "_queries", queries)
    monkeypatch.setattr("attnres.idlr.attnres_routed", read)
    embedding = torch.arange(12.).reshape(2, 6)[:, ::2].requires_grad_()
    state = IDLRState.from_embedding(embedding)
    assert state.boundary_write is embedding
    assert state.history.data_ptr() == embedding.data_ptr()
    assert state.history.shape == (1, *embedding.shape)

    router = IDLRBlock(rank=1, reads=2)
    layers = (lambda x: 2 * x, lambda x: x + 3)
    calls = []
    router.register_forward_pre_hook(lambda module, inputs: calls.append(inputs))

    first = router.step(state, layers, history_mode=history_mode)
    w1 = 2 * embedding
    w2 = w1 + embedding[..., :1] + 3
    completed = w1 + w2 if history_mode == "block" else w2
    second = router.step(first, layers, history_mode=history_mode)
    w3 = 2 * (completed + w2[..., :1])
    w4 = w3 + w2[..., :1] + 3
    expected_history = torch.stack(
        (embedding, w1 + w2, w3 + w4) if history_mode == "block" else (embedding, w1, w2, w3, w4)
    )
    torch.testing.assert_close(first.boundary_write, w2)
    torch.testing.assert_close(second.history, expected_history)
    torch.testing.assert_close(second.boundary_write, w4)
    assert len(calls) == 2
    assert calls[1][0] is first.history and calls[1][1] is first.boundary_write
    actual_grad, = torch.autograd.grad(second.history.sum() + second.boundary_write.sum(), embedding)
    expected_grad, = torch.autograd.grad(expected_history.sum() + w4.sum(), embedding)
    torch.testing.assert_close(actual_grad, expected_grad)
