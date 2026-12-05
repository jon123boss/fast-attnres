"""Explicit affine, dynamic, and projected depth routing.

The existing :func:`attnres.attnres` operator is intentionally unaffected.  This
module adds a separate, opt-in contract, with an explicitly requested PyTorch
reference for CPU mathematics and gradient checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import torch
from torch import Tensor

from ._sources import _EPS, _MAX_SOURCES, _MAX_WIDTH

Coefficient = float | Tensor


@dataclass(frozen=True)
class RoutingTransform:
    """A routing feature transform ``b + a * norm(c * z + d)``.

    Each coefficient is a finite real scalar or a floating scalar / ``[R]``
    tensor (``[1]`` is also accepted).  Tensors remain ordinary autograd
    inputs; storing a parameter here does not register it with an ``nn.Module``.
    ``rms_norm=False`` makes ``norm`` the identity.  When ``projection`` is
    supplied, ``z = F.linear(full_source, projection)`` with weight ``[R,D]``.
    It is an independent projection, without weight normalization or bias.

    A literal ``a=0`` describes a static feature ``b`` and skips its input.
    A tensor containing zero is *not* treated as a static constant: its
    derivative and the full dynamic graph are retained.
    """

    a: Coefficient = 1.0
    b: Coefficient = 0.0
    c: Coefficient = 1.0
    d: Coefficient = 0.0
    rms_norm: bool = True
    projection: Tensor | None = None


_DEFAULT_TRANSFORM = RoutingTransform()
_LAYOUTS = ("auto", "split", "shared_tail", "projected")
_BACKENDS = ("auto", "triton", "reference")
_REFERENCE_DTYPES = (torch.bfloat16, torch.float32, torch.float64)


def _static(transform: RoutingTransform) -> bool:
    return isinstance(transform.a, Real) and not isinstance(transform.a, bool) and transform.a == 0


def _validate_scalar(value, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    value = float(value)
    # Backed symbolic floats occur when Dynamo traces a dynamic scale/epsilon.
    # math.isfinite returns a Python bool through a non-Tensor torch op there,
    # breaking fullgraph tracing. Ordered comparisons preserve the same finite
    # scalar contract (including NaN rejection) and are traceable guards.
    if not (-float("inf") < value < float("inf")) or (positive and value <= 0.0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")



def _literal(value: Coefficient, expected: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and value == expected


def _choice(value: str, name: str, choices: tuple[str, ...]) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}")


def _sources(values, *, reference: bool):
    """Read tensor metadata without stacking or copying source tensors."""
    if isinstance(values, Tensor):
        if values.ndim < 2:
            raise ValueError("values must have shape [S,...,D]")
        count = values.shape[0]
        shape = tuple(values.shape[1:])
        first = values
        checked = (values,)
    elif isinstance(values, (tuple, list)):
        count = len(values)
        if not 1 <= count <= _MAX_SOURCES:
            raise ValueError(f"supported source envelope is 1<=S<={_MAX_SOURCES}")
        if any(not isinstance(source, Tensor) for source in values):
            raise TypeError("values must contain only tensors")
        first = values[0]
        shape = tuple(first.shape)
        if len(shape) < 1:
            raise ValueError("each source must have shape [...,D]")
        checked = values
        if any(tuple(source.shape) != shape for source in checked):
            raise ValueError("all source tensors must have the same logical shape")
    else:
        raise TypeError("values must be a tensor or a list/tuple of tensors")
    if not 1 <= count <= _MAX_SOURCES:
        raise ValueError(f"supported source envelope is 1<=S<={_MAX_SOURCES}")
    if any(size < 1 for size in shape):
        raise ValueError("source dimensions must be positive")
    if not 1 <= shape[-1] <= _MAX_WIDTH:
        raise ValueError(f"supported value envelope is 1<=D<={_MAX_WIDTH}")
    dtypes = _REFERENCE_DTYPES if reference else (torch.bfloat16,)
    if first.dtype not in dtypes:
        qualifier = "BF16, FP32, or FP64" if reference else "BF16"
        raise TypeError(f"values must use {qualifier} storage")
    if any(source.dtype != first.dtype or source.device != first.device for source in checked):
        raise TypeError("all source tensors must match the first source dtype/device")
    return count, shape, first


def _feature_tensor(value: Tensor, shape, first: Tensor, name: str, *, reference: bool) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor")
    if tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    allowed = _REFERENCE_DTYPES if reference else (torch.bfloat16, torch.float32)
    if value.dtype not in allowed:
        raise TypeError(f"{name} must use floating routing storage")
    if value.device != first.device:
        raise TypeError(f"{name} must be on the values device")


def _transform(transform, rank, width, first, name, *, reference):
    if not isinstance(transform, RoutingTransform):
        raise TypeError(f"{name} must be a RoutingTransform")
    if not isinstance(transform.rms_norm, bool):
        raise TypeError(f"{name}.rms_norm must be a bool")
    allowed = _REFERENCE_DTYPES if reference else (torch.bfloat16, torch.float32)
    for field in ("a", "b", "c", "d"):
        value = getattr(transform, field)
        label = f"{name}.{field}"
        if isinstance(value, Tensor):
            if value.ndim > 1 or (value.ndim == 1 and value.shape[0] not in (1, rank)):
                raise ValueError(f"{label} must be scalar, [1], or [{rank}]")
            if value.dtype not in allowed:
                raise TypeError(f"{label} must use floating routing storage")
            if value.device != first.device:
                raise TypeError(f"{label} must be on the values device")
        else:
            _validate_scalar(value, label)
    if transform.projection is not None:
        _feature_tensor(transform.projection, (rank, width), first,
                        f"{name}.projection", reference=reference)
    return transform


def _key_transforms(key, count, rank, width, first, *, reference):
    if key is None:
        key = _DEFAULT_TRANSFORM
    if isinstance(key, (list, tuple)):
        if len(key) != count:
            raise ValueError("key transform count must equal the source count")
        # Common shared-transform case: no repeated coefficient/projection metadata.
        if all(item is key[0] for item in key[1:]):
            return _transform(key[0], rank, width, first, "key[0]", reference=reference)
        # Cache by identity only, not equality; distinct parameters keep their edges.
        if not torch.compiler.is_compiling():
            checked = {}
            for index, item in enumerate(key):
                identity = id(item)
                if identity not in checked:
                    checked[identity] = _transform(
                        item, rank, width, first, f"key[{index}]", reference=reference)
            transforms = tuple(checked[id(item)] for item in key)
        else:
            transforms = tuple(
                _transform(item, rank, width, first, f"key[{index}]", reference=reference)
                for index, item in enumerate(key))
        # A sequence is not necessarily heterogeneous.  Repeated transforms
        # share one fused routing path, including their shared parameter
        # gradients.  Compare tensor identity, never values: equal-valued
        # independent parameters must keep separate autograd edges, and no
        # device-to-host synchronization belongs in this metadata check.
        if all(_same_transform(transforms[0], item) for item in transforms[1:]):
            return transforms[0]
        return transforms
    return _transform(key, rank, width, first, "key", reference=reference)


def _same_transform(first: RoutingTransform, other: RoutingTransform) -> bool:
    if first is other:
        return True
    if first.rms_norm != other.rms_norm or first.projection is not other.projection:
        return False
    for field in ("a", "b", "c", "d"):
        left, right = getattr(first, field), getattr(other, field)
        if left is right:
            continue
        if isinstance(left, Tensor) or isinstance(right, Tensor) or left != right:
            return False
    return True


def _key_input_validation(key_inputs, count, shape, rank, first, *, reference):
    if key_inputs is None:
        return
    feature_shape = (*shape[:-1], rank)
    if isinstance(key_inputs, Tensor):
        _feature_tensor(key_inputs, (count, *feature_shape), first,
                        "key_inputs", reference=reference)
    elif isinstance(key_inputs, (list, tuple)):
        if len(key_inputs) != count:
            raise ValueError("key_inputs count must equal the source count")
        for index, tensor in enumerate(key_inputs):
            _feature_tensor(tensor, feature_shape, first,
                            f"key_inputs[{index}]", reference=reference)
        if any(tensor.dtype != key_inputs[0].dtype for tensor in key_inputs):
            raise TypeError("all key_inputs must have the same dtype")
    else:
        raise TypeError("key_inputs must be a tensor or a list/tuple of tensors")


def _is_legacy_key(transform: RoutingTransform) -> bool:
    return (transform.projection is None and transform.rms_norm
            and _literal(transform.a, 1) and _literal(transform.b, 0)
            and _literal(transform.c, 1) and _literal(transform.d, 0))


def _as_accumulator(value, dtype):
    return value.to(dtype=dtype) if isinstance(value, Tensor) else float(value)


def _apply_transform(source, transform, rank, offset, dtype, eps, supplied=None,
                     *, center_bias=False):
    b = _as_accumulator(transform.b, dtype)
    if center_bias:
        # A common key bias adds the same dot(b, q) to every source score.
        # Remove it before rounding can erase score differences. Multiplication
        # retains a zero autograd edge for finite tensors and propagates NaN/Inf.
        b = b * 0.0
    if _static(transform):
        # Only a Python literal zero can remove the input graph.  A trainable
        # tensor initialized at zero must continue through the dynamic formula.
        return b
    if supplied is not None:
        z = supplied.to(dtype=dtype)
    elif transform.projection is not None:
        z = torch.nn.functional.linear(source, transform.projection.to(dtype=dtype))
    else:
        z = source[..., offset:offset + rank]
    x = _as_accumulator(transform.c, dtype) * z + _as_accumulator(transform.d, dtype)
    if transform.rms_norm:
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    return b + _as_accumulator(transform.a, dtype) * x


def _reference(values, latest, rank, key, query, key_offset, query_offset,
               eps, scale, key_inputs, query_input):
    first = values if isinstance(values, Tensor) else values[0]
    dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
    # One source cast feeds BOTH the routing and the mixture.  In particular,
    # implicit-key and direct-value gradients meet before BF16 conversion.
    if isinstance(values, Tensor):
        packed = values.to(dtype=dtype)
        sources = tuple(packed.unbind(0))
    else:
        sources = tuple(source.to(dtype=dtype) for source in values)
        packed = torch.stack(sources)
    shared_key = not isinstance(key, tuple)
    transforms = key if not shared_key else (key,) * len(sources)
    raw_keys = (tuple(key_inputs.unbind(0)) if isinstance(key_inputs, Tensor)
                else key_inputs)
    latest_acc = None if latest is None else latest.to(dtype=dtype)
    query_features = _apply_transform(latest_acc, query, rank, query_offset, dtype,
                                      eps, supplied=query_input)
    # Scalars and [R] static tensors broadcast across all carried token axes.
    logits = []
    for index, (source, transform) in enumerate(zip(sources, transforms)):
        supplied = None if raw_keys is None else raw_keys[index]
        features = _apply_transform(source, transform, rank, key_offset, dtype,
                                    eps, supplied=supplied, center_bias=shared_key)
        product = features * query_features
        # A fully scalar static query/key still denotes an R-vector; use an
        # explicit broadcast instead of silently dropping the routing width.
        if not isinstance(product, Tensor):
            product = torch.full((*source.shape[:-1], rank), product,
                                 dtype=dtype, device=source.device)
        else:
            product = product.expand(*source.shape[:-1], rank)
        logits.append(product.sum(dim=-1) * scale)
    weights = torch.softmax(torch.stack(logits), dim=0)
    return (weights.unsqueeze(-1) * packed).sum(dim=0).to(dtype=first.dtype)


def attnres_routed(
    values: Tensor | list[Tensor] | tuple[Tensor, ...],
    latest: Tensor | None = None,
    *,
    rank: int,
    key: RoutingTransform | list[RoutingTransform] | tuple[RoutingTransform, ...] | None = None,
    query: RoutingTransform | None = None,
    layout: str = "auto",
    key_inputs: Tensor | list[Tensor] | tuple[Tensor, ...] | None = None,
    query_input: Tensor | None = None,
    eps: float = _EPS,
    scale: float = 1.0,
    backend: str = "auto",
) -> Tensor:
    """Read full-width sources using independently configured keys and query.

    For source ``v_s`` and the *latest sublayer output* ``latest``, apply
    ``b + a * RMSNorm(c*z+d)`` independently to key and query features, then
    return ``sum_s softmax_s(scale * dot(key_s, query)) * v_s``.  Either
    normalization may be disabled.  ``scale`` defaults to 1; a dynamic
    ``1/sqrt(rank)`` scale is an explicit architectural choice.

    ``layout='auto'`` takes keys from ``v_s[..., -rank:]``.  When ``rank`` is
    even and ``rank < D/2``, queries use ``latest[..., -2*rank:-rank]``;
    otherwise queries use ``latest[..., -rank:]``.  ``'split'`` enforces that
    strict condition, while ``'shared_tail'`` always uses the last ``rank``
    coordinates for both.  These choices only affect unprojected inputs.

    Each transform may instead supply an independent ``[rank,D]`` projection.
    ``key_inputs`` accepts writer-emitted raw features ``[S,...,rank]`` (or an
    ordered sequence); ``query_input`` supplies ``[...,rank]`` features of the
    latest output.  They replace the corresponding projection/slice *before*
    the affine/RMS operation.  ``layout='projected'`` requires a projection or
    supplied features for every dynamic side.  A supplied input and a
    projection on the same side are mutually exclusive.

    ``key`` can be one shared transform or a sequence of ``S`` transforms,
    allowing source-specific static keys and mixtures.  A literal ``a=0``
    makes that side static ``b``.  A tensor ``a`` is always differentiable,
    including when initialized to zero.  Dynamic queries require ``latest``
    or ``query_input`` explicitly: a partial Block sum is never silently used
    as the latest writer output.  Inputs are ordinary graph tensors; there is
    no persistent cache or invalidation policy hidden in this operator.

    A key transform shared by every source is evaluated with its common
    additive bias centered to zero before scoring. This is the same equation
    in exact arithmetic, avoids cancellation from large common logits, and
    gives its finite bias an exact zero gradient. Source-specific biases and
    all query biases retain their ordinary behavior; nonfinite biases still
    propagate nonfinite output.

    ``auto`` and ``triton`` require CUDA BF16 values.  Exact old static-query
    semantics under ``auto`` delegate to the unchanged legacy operator;
    ``triton`` explicitly selects the new fused implementation.  New CUDA
    paths require device qualification before performance claims.  The
    explicit ``reference`` backend accepts BF16/FP32/FP64 on CPU or CUDA for
    validation, using FP32 accumulation (FP64 for FP64 values).  No backend
    silently falls back to a CPU implementation.  The CUDA contract provides
    first-order autograd; higher-order derivatives are not supported.
    """
    _choice(backend, "backend", _BACKENDS)
    _choice(layout, "layout", _LAYOUTS)
    reference = backend == "reference"
    count, shape, first = _sources(values, reference=reference)
    width = shape[-1]
    if isinstance(rank, bool) or not isinstance(rank, Integral):
        raise TypeError("rank must be an integer")
    if not 1 <= rank <= width:
        raise ValueError("rank must satisfy 1<=R<=D")
    _validate_scalar(eps, "eps", positive=True)
    _validate_scalar(scale, "scale")
    key = _key_transforms(key, count, rank, width, first, reference=reference)
    query = _transform(_DEFAULT_TRANSFORM if query is None else query,
                       rank, width, first, "query", reference=reference)
    transforms = key if isinstance(key, tuple) else (key,)
    _key_input_validation(key_inputs, count, shape, rank, first, reference=reference)
    if key_inputs is not None and any(item.projection is not None for item in transforms):
        raise ValueError("key_inputs and key projection are mutually exclusive")
    if query_input is not None:
        _feature_tensor(query_input, (*shape[:-1], rank), first,
                        "query_input", reference=reference)
        if query.projection is not None:
            raise ValueError("query_input and query projection are mutually exclusive")
    if latest is not None:
        _feature_tensor(latest, shape, first, "latest", reference=reference)
        if latest.dtype != first.dtype:
            raise TypeError("latest must match the values dtype")
    if not _static(query) and latest is None and query_input is None:
        raise ValueError("a dynamic query requires explicit latest or query_input")
    split = rank * 2 < width and rank % 2 == 0
    if layout == "split" and not split:
        raise ValueError("split layout requires even rank with rank < D/2")
    if layout == "projected":
        if key_inputs is None and any(not _static(item) and item.projection is None
                                      for item in transforms):
            raise ValueError("projected layout requires key_inputs or every dynamic key projection")
        if query_input is None and not _static(query) and query.projection is None:
            raise ValueError("projected layout requires query_input or a dynamic query projection")
    key_offset = width - rank
    query_offset = width - (2 * rank if layout in ("auto", "split") and split else rank)
    if reference:
        with torch.autocast(device_type=first.device.type, enabled=False):
            return _reference(values, latest, rank, key, query, key_offset, query_offset,
                              float(eps), float(scale), key_inputs, query_input)
    if not first.is_cuda:
        raise RuntimeError("attnres_routed requires CUDA BF16 tensors; use backend='reference' for CPU validation")
    if (backend == "auto" and key_inputs is None and query_input is None
            and all(_is_legacy_key(item) for item in transforms) and _static(query)
            and isinstance(query.b, Tensor) and tuple(query.b.shape) == (rank,)
            and query.b.dtype == torch.bfloat16):
        from .api import attnres

        return attnres(values, query.b, eps=eps, scale=scale)
    from ._kernels.routed import routed_attnres

    return routed_attnres(values, latest, rank=rank, key=key, query=query,
                          key_offset=key_offset, query_offset=query_offset,
                          eps=float(eps), scale=float(scale), key_inputs=key_inputs,
                          query_input=query_input)


__all__ = ["RoutingTransform", "attnres_routed"]
