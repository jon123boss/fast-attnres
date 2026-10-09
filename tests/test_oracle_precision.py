"""Check the operator's single BF16 gradient boundary against FP64 equations."""
import pytest
import torch

from validation.oracle import oracle
from validation.historical_oracle_2_0_1 import oracle as historical_oracle


@pytest.mark.parametrize('sequence', [False, True])
def test_value_and_routing_adjoints_combine_before_bf16_cast(sequence):
    torch.manual_seed(0)
    values = torch.randn(3, 2, 4, dtype=torch.bfloat16, requires_grad=True)
    query = torch.randn(3, dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn(2, 4, dtype=torch.bfloat16)
    sources = tuple(values.unbind(0)) if sequence else values
    actual = oracle(sources, query, eps=1e-5)
    historical = historical_oracle(sources, query, eps=1e-5)
    torch.testing.assert_close(actual, historical, rtol=0, atol=0)
    v = values.double()
    k = v[..., -3:]
    logits = (k * torch.rsqrt(k.square().mean(-1, keepdim=True) + 1e-5)
              * query.double()).sum(-1)
    expected = (logits.softmax(0)[..., None] * v).sum(0).to(torch.bfloat16)
    gradient = torch.autograd.grad(actual, values, upstream)[0]
    high_precision = torch.autograd.grad(expected, values, upstream)[0]
    old_gradient = torch.autograd.grad(historical, values, upstream)[0]
    torch.testing.assert_close(gradient, high_precision, rtol=0, atol=0)
    assert not torch.equal(old_gradient, high_precision)


def test_compiled_consumer_accumulation_matches_fp64_sum_before_bf16_store():
    from validation.source_checks import _consumer_gradients

    contributions = torch.tensor([2.15625, 31.25, -33.75, 0., -.36328125],
                                 dtype=torch.bfloat16)
    leaf = torch.tensor(1., dtype=torch.bfloat16, requires_grad=True)
    outputs = tuple(leaf * value for value in contributions)
    weights = torch.ones_like(contributions)
    actual, = _consumer_gradients(outputs, (leaf,), weights, fused_accumulation=True)
    expected = contributions.double().sum().to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.item() == -.70703125
    outputs = tuple(leaf * value for value in contributions)
    eager, = _consumer_gradients(outputs, (leaf,), weights)
    assert not torch.equal(eager, expected)


def test_per_consumer_gate_rejects_errors_that_cancel_in_the_total():
    from validation.source_checks import _consumer_gradients

    leaf = torch.tensor(1., dtype=torch.bfloat16, requires_grad=True)
    actual = (leaf * 1., leaf * -1.)
    expected = (leaf * 1.25, leaf * -1.25)
    # Both aggregate gradients are zero, but neither read is correct.
    with pytest.raises(AssertionError):
        _consumer_gradients(actual, (leaf,), torch.ones(2, dtype=torch.bfloat16),
                            fused_accumulation=True, reference_outputs=expected)
