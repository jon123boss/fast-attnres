"""Integration examples for shared-history residual reads.

Run with CUDA BF16 support::

    python examples/multiquery.py

The optional ``multi_linear`` composition below accepts a callable argument;
this repository does not depend on a projection package.  These are residual
read examples, not claims of complete MUDDFormer or MoE model equivalence.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from attnres import attnres, attnres_multi, attnres_selected


def role_decoupled_attention_inputs(
    sources: Sequence[Tensor], q_qk: Tensor, q_v: Tensor,
) -> tuple[Tensor, Tensor]:
    """RD-AttnRes: Q and K share one residual read; V has its own read."""
    states = attnres_multi(tuple(sources), [q_qk, q_v])
    return states[0], states[1]


def fully_decoupled_attention_inputs(
    sources: Sequence[Tensor], q_q: Tensor, q_k: Tensor, q_v: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Q, K and V each receive an independently routed residual mixture."""
    h_q, h_k, h_v = attnres_multi(tuple(sources), [q_q, q_k, q_v])
    return h_q, h_k, h_v


def qkvr_inputs(
    sources: Sequence[Tensor], queries: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Four query rows may represent Q, K, V and a residual/bypass read."""
    if queries.shape[0] != 4:
        raise ValueError("Q/K/V/R example requires four query rows")
    h_q, h_k, h_v, h_r = attnres_multi(tuple(sources), queries)
    return h_q, h_k, h_v, h_r


def expert_reads(
    sources: Sequence[Tensor], q_router: Tensor, router_weight: Tensor,
    expert_query_bank: Tensor, *, top_k: int = 2,
) -> tuple[Tensor, Tensor]:
    """A shared router chooses experts before their residual reads execute.

    ``router_weight`` is ``[E,D]``; outputs are states ``[...,K,D]`` and IDs
    ``[...,K]``.  The caller chooses how each selected expert transforms the
    state and how its output is weighted; this operator adds no MoE gating.
    """
    router_state = attnres(tuple(sources), q_router)
    ids = F.linear(router_state, router_weight).topk(top_k, dim=-1).indices
    return attnres_selected(tuple(sources), expert_query_bank, ids), ids


def rd_project(
    sources: Sequence[Tensor], q_qk: Tensor, q_v: Tensor,
    weights: tuple[Tensor, Tensor, Tensor], *, multi_linear: Callable | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compose residual reads with a caller-supplied multi-linear primitive.

    Query-major output makes both full-width state views contiguous for an
    ordinary linear consumer.  No output reorder or source-history projection
    is needed.  ``weights`` follows ``F.linear``'s ``[out_features,D]`` layout.
    """
    states = attnres_multi(tuple(sources), [q_qk, q_v], output_layout="query_major")
    unique_inputs = (states[0], states[1])
    if multi_linear is not None:
        return multi_linear(unique_inputs=unique_inputs, input_ids=(0, 0, 1), weights=weights)
    w_q, w_k, w_v = weights
    return (F.linear(unique_inputs[0], w_q), F.linear(unique_inputs[0], w_k),
            F.linear(unique_inputs[1], w_v))


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("This example requires a CUDA GPU; production has no CPU fallback.")
    torch.manual_seed(131)
    dtype = torch.bfloat16
    sources = [torch.randn(2, 8, 64, device="cuda", dtype=dtype, requires_grad=True)
               for _ in range(5)]
    queries = torch.randn(4, 16, device="cuda", dtype=dtype, requires_grad=True)
    dense = attnres_multi(sources, queries)
    token_major = attnres_multi(sources, queries, output_layout="token_major")
    bank = torch.randn(8, 16, device="cuda", dtype=dtype, requires_grad=True)
    ids = torch.randint(8, (2, 8, 2), device="cuda")
    selected = attnres_selected(sources, bank, ids)
    (dense.float().square().mean() + selected.float().square().mean()).backward()
    print("Dense [M,B,T,D]:", tuple(dense.shape))
    print("Dense [B,T,M,D]:", tuple(token_major.shape))
    print("Selected [B,T,K,D]:", tuple(selected.shape))
    print("Source/query/bank gradient shapes:",
          tuple(sources[0].grad.shape), tuple(queries.grad.shape), tuple(bank.grad.shape))


if __name__ == "__main__":
    main()
