"""Explicit opt-in optimizations; no change to the released training API."""
from __future__ import annotations
import torch
from torch import Tensor
from ._sources import _EPS
from .multiquery import (_normalize_queries, _normalize_values, _validate_ids,
                         _validate_bank, _validate_choice, _OUTPUT_LAYOUTS, _STRATEGIES)
from ._kernels.multiquery_ops import _OP_KWARGS

@torch.library.custom_op("attnres::_multiquery_inference", mutates_args=(),
                         device_types="cuda", **_OP_KWARGS)
def _multiquery_inference(sources: list[Tensor], queries: Tensor,
                          selected_ids: Tensor | None, packed: bool, eps: float,
                          scale: float, strategy: str, output_layout: str) -> Tensor:
    if selected_ids is not None:
        torch._assert_async(((selected_ids >= 0) & (selected_ids < queries.shape[0])).all(),
                            "selected_ids must satisfy 0 <= id < query_bank.shape[0]")
    from ._kernels.multiquery_inference import inference
    return inference(sources, queries, selected_ids, packed, eps, scale, strategy, output_layout)

@_multiquery_inference.register_fake
def _fake(sources, queries, selected_ids, packed, eps, scale, strategy, output_layout):
    first = sources[0]
    shape = first.shape[1:] if packed else first.shape
    m = queries.shape[0] if selected_ids is None else selected_ids.shape[-1]
    out_shape = (m, *shape) if output_layout == "query_major" else (*shape[:-1], m, shape[-1])
    return first.new_empty(out_shape)


def _require_inference(sources, queries):
    if torch.is_grad_enabled() and (queries.requires_grad or any(v.requires_grad for v in sources)):
        raise RuntimeError("inference-only API: use torch.no_grad() or the training API")


def attnres_multi_inference(values, queries, *, eps=_EPS, scale=1.,
                            output_layout="query_major", strategy="auto"):
    """Dense shared-history inference; same layouts and equations as attnres_multi."""
    _validate_choice(output_layout, "output_layout", _OUTPUT_LAYOUTS)
    _validate_choice(strategy, "strategy", _STRATEGIES)
    normalized, first_query, count = _normalize_queries(queries)
    sources, packed, first, _ = _normalize_values(values, first_query, eps, scale)
    if not first.is_cuda:
        raise RuntimeError("attnres_multi_inference requires CUDA BF16 tensors")
    bank = normalized if isinstance(normalized, Tensor) else torch.stack(normalized)
    _require_inference(sources, bank)
    return _multiquery_inference(sources, bank, None, packed, float(eps), float(scale), strategy, output_layout)


def attnres_selected_inference(values, query_bank, selected_ids, *, eps=_EPS,
                               scale=1., strategy="auto"):
    """Selected-query inference; only selected slots are evaluated."""
    _validate_choice(strategy, "strategy", _STRATEGIES)
    _validate_bank(query_bank, "query_bank", dense=False)
    sources, packed, first, shape = _normalize_values(values, query_bank.select(0, 0), eps, scale)
    _validate_ids(selected_ids, shape, first.device)
    if not first.is_cuda:
        raise RuntimeError("attnres_selected_inference requires CUDA BF16 tensors")
    _require_inference(sources, query_bank)
    return _multiquery_inference(sources, query_bank, selected_ids, packed, float(eps), float(scale), strategy, "token_major")

__all__ = ["attnres_multi_inference", "attnres_selected_inference"]
