"""Opaque generalized routing operators with fake and first-order autograd contracts.

Triton is imported lazily, so package import and FakeTensor validation work on
CPU hosts.  The original single/multi-query operators are not modified.
"""
from __future__ import annotations

import inspect
import math
from typing import Any

import torch


_OP_KWARGS: dict[str, object] = {}
if ("tags" in inspect.signature(torch.library.custom_op).parameters
        and hasattr(torch, "Tag") and hasattr(torch.Tag, "flexible_layout")):
    _OP_KWARGS = {"tags": (torch.Tag.flexible_layout,)}


@torch.library.custom_op("attnres::_routed_forward_with_aux", mutates_args=(),
                         device_types="cuda", **_OP_KWARGS)
def routed_with_aux(
    sources: list[torch.Tensor], keys: list[torch.Tensor], query_input: torch.Tensor | None,
    coefficients: list[torch.Tensor], indices: list[int], constants: list[float],
    packed: bool, keys_packed: bool, rank: int, key_offset: int,
    key_norm: bool, query_norm: bool, eps: float, scale: float,
    coefficient_grad_mask: list[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .routed import forward
    return forward(sources, keys, query_input, coefficients, indices, constants,
                   packed, keys_packed, rank, key_offset, key_norm, query_norm, eps, scale)


@torch.library.custom_op("attnres::_routed_inference", mutates_args=(),
                         device_types="cuda", **_OP_KWARGS)
def routed_inference(
    sources: list[torch.Tensor], keys: list[torch.Tensor], query_input: torch.Tensor | None,
    coefficients: list[torch.Tensor], indices: list[int], constants: list[float],
    packed: bool, keys_packed: bool, rank: int, key_offset: int,
    key_norm: bool, query_norm: bool, eps: float, scale: float,
) -> torch.Tensor:
    from .routed import forward
    return forward(sources, keys, query_input, coefficients, indices, constants,
                   packed, keys_packed, rank, key_offset, key_norm, query_norm,
                   eps, scale, save_aux=False)


@torch.library.custom_op("attnres::_routed_backward", mutates_args=(),
                         device_types="cuda", **_OP_KWARGS)
def routed_backward(
    sources: list[torch.Tensor], keys: list[torch.Tensor], query_input: torch.Tensor | None,
    coefficients: list[torch.Tensor], indices: list[int], constants: list[float],
    packed: bool, keys_packed: bool, rank: int, key_offset: int,
    key_norm: bool, query_norm: bool, eps: float, scale: float,
    mixed: torch.Tensor, logits: torch.Tensor, stats: torch.Tensor, grad_output: torch.Tensor,
    coefficient_grad_mask: list[bool] | None = None,
) -> list[torch.Tensor]:
    from .routed import backward
    dv, dk, dq, dp = backward(sources, keys, query_input, coefficients, indices, constants,
                               packed, keys_packed, rank, key_offset, key_norm, query_norm,
                               eps, scale, mixed, logits, stats, grad_output,
                               coefficient_grad_mask=coefficient_grad_mask)
    return dv + dk + ([] if dq is None else [dq]) + dp


@routed_with_aux.register_fake
def _forward_fake(sources, keys, query_input, coefficients, indices, constants,
                  packed, keys_packed, rank, key_offset, key_norm, query_norm, eps, scale,
                  coefficient_grad_mask=None):
    first = sources[0]
    shape = tuple(first.shape[1:] if packed else first.shape)
    n = math.prod(shape[:-1])
    s = first.shape[0] if packed else len(sources)
    return (first.new_empty(shape), first.new_empty((n, shape[-1]), dtype=torch.float32),
            first.new_empty((s, n), dtype=torch.float32),
            first.new_empty((2, n), dtype=torch.float32))


@routed_inference.register_fake
def _inference_fake(sources, keys, query_input, coefficients, indices, constants,
                    packed, keys_packed, rank, key_offset, key_norm, query_norm, eps, scale):
    first = sources[0]
    return first.new_empty(tuple(first.shape[1:] if packed else first.shape))


@routed_backward.register_fake
def _backward_fake(sources, keys, query_input, coefficients, indices, constants,
                   packed, keys_packed, rank, key_offset, key_norm, query_norm, eps,
                   scale, mixed, logits, stats, grad_output, coefficient_grad_mask=None):
    if coefficient_grad_mask is None:
        coefficient_grad_mask = [True] * len(coefficients)
    if len(coefficient_grad_mask) != len(coefficients):
        raise ValueError("coefficient_grad_mask must match coefficients")
    return ([s.new_empty(s.shape) for s in sources] + [k.new_empty(k.shape) for k in keys]
            + ([] if query_input is None else [query_input.new_empty(query_input.shape)])
            + [p.new_empty(p.shape) for p, needed in zip(coefficients, coefficient_grad_mask)
               if needed])


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    sources, keys, query_input, coefficients = inputs[:4]
    configuration = inputs[4:14]
    coefficient_grad_mask = inputs[14] if len(inputs) > 14 else None
    if coefficient_grad_mask is None:
        coefficient_grad_mask = [p.requires_grad for p in coefficients]
    if len(coefficient_grad_mask) != len(coefficients):
        raise ValueError("coefficient_grad_mask must match coefficients")
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*sources, *keys, query_input, *coefficients, *output[1:])
    ctx.source_count = len(sources)
    ctx.key_count = len(keys)
    ctx.coefficient_count = len(coefficients)
    ctx.configuration = configuration
    # The public adapter supplies these flags before the opaque operator.
    # Backward/AOT inputs may be detached; reading requires_grad there would
    # silently discard trainable parameters or compute frozen gradients.
    ctx.coefficient_grad_mask = coefficient_grad_mask


def _backward(ctx: Any, grad_output, _gm=None, _gl=None, _gs=None):
    ns, nk, np = ctx.source_count, ctx.key_count, ctx.coefficient_count
    # setup_context receives filled defaults, whereas the dispatcher may
    # remove the optional mask from the actual autograd input structure.
    # Match that structure for both old calls and explicit-mask calls.
    # PyTorch treats an empty non-Tensor list (notably mask=[]) as an empty
    # TensorList in its pytree contract. Return [] for that input, not None.
    metadata_gradients = tuple(
        [] if isinstance(needed, list) and not needed else None
        for needed in ctx.needs_input_grad[4:])
    if grad_output is None:
        return ([None] * ns, [None] * nk, None, [None] * np,
                *metadata_gradients)
    saved = ctx.saved_tensors
    sources = list(saved[:ns])
    keys = list(saved[ns:ns + nk])
    query_input = saved[ns + nk]
    coefficients = list(saved[ns + nk + 1:ns + nk + 1 + np])
    mixed, logits, stats = saved[-3:]
    gradients = routed_backward(sources, keys, query_input, coefficients,
                                *ctx.configuration, mixed, logits, stats, grad_output,
                                ctx.coefficient_grad_mask)
    dv, dk = gradients[:ns], gradients[ns:ns + nk]
    dq = gradients[ns + nk] if query_input is not None else None
    active_dp = iter(gradients[ns + nk + (query_input is not None):])
    dp = [next(active_dp) if needed else None for needed in ctx.coefficient_grad_mask]
    return dv, dk, dq, dp, *metadata_gradients


def _reject_double_backward(ctx: Any, *gradients: Any):
    raise RuntimeError("generalized routing supports first-order autograd only; double backward is unsupported")


torch.library.register_autograd(routed_with_aux, _backward, setup_context=_setup_context)
torch.library.register_autograd(routed_backward, _reject_double_backward)


__all__ = ["routed_with_aux", "routed_inference", "routed_backward"]
