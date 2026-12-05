"""Independent scalar-by-token oracle for the opt-in routed operator.

This file does not import production routing helpers.  It deliberately uses a
different computation structure: individual vector dot products and a matrix
vector mixture per token, instead of the implementation's vectorized formulas.
It is a validation artifact, not an execution backend or performance baseline.
"""

from __future__ import annotations

import math

import torch


def _field(transform, name):
    defaults = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0,
                "rms_norm": True, "projection": None}
    if transform is None:
        return defaults[name]
    if isinstance(transform, dict):
        return transform.get(name, defaults[name])
    return getattr(transform, name)


def _route(source, transform, supplied, offset, rank, dtype, device, eps):
    def coefficient(name):
        value = _field(transform, name)
        return (value.to(dtype=dtype) if isinstance(value, torch.Tensor)
                else torch.tensor(value, dtype=dtype, device=device)).expand(rank)

    gate = _field(transform, "a")
    if not isinstance(gate, torch.Tensor) and gate == 0:
        return coefficient("b")
    projection = _field(transform, "projection")
    if supplied is not None:
        feature = supplied.to(dtype=dtype)
    elif projection is not None:
        feature = torch.mv(projection.to(dtype=dtype), source)
    else:
        feature = source[offset:offset + rank]
    feature = coefficient("c") * feature + coefficient("d")
    if _field(transform, "rms_norm"):
        # A scalar squared norm makes the exact normalization dimension clear.
        denominator = torch.sqrt(torch.dot(feature, feature) / rank + eps)
        feature = feature / denominator
    return coefficient("b") + coefficient("a") * feature


def routing_oracle(values, latest=None, *, rank, key=None, query=None,
                   layout="auto", key_inputs=None, query_input=None,
                   eps=2**-23, scale=1.0):
    """Evaluate already valid inputs with ordinary autograd, on CPU or CUDA."""
    packed_input = isinstance(values, torch.Tensor)
    first = values if packed_input else values[0]
    source_shape = tuple(first.shape[1:] if packed_input else first.shape)
    width = source_shape[-1]
    dtype = torch.float64 if first.dtype == torch.float64 else torch.float32
    sources = (tuple(values.to(dtype=dtype).unbind(0)) if packed_input
               else tuple(source.to(dtype=dtype) for source in values))
    sources = tuple(source.reshape(-1, width) for source in sources)
    if latest is not None:
        latest = latest.to(dtype=dtype).reshape(-1, width)
    if key_inputs is not None:
        if isinstance(key_inputs, torch.Tensor):
            key_inputs = tuple(key_inputs.to(dtype=dtype).unbind(0))
        key_inputs = tuple(item.to(dtype=dtype).reshape(-1, rank) for item in key_inputs)
    if query_input is not None:
        query_input = query_input.to(dtype=dtype).reshape(-1, rank)
    transforms = key if isinstance(key, (tuple, list)) else (key,) * len(sources)
    query_offset = width - rank
    if layout in ("auto", "split") and rank % 2 == 0 and rank * 2 < width:
        query_offset = width - 2 * rank
    outputs = []
    with torch.autocast(device_type=first.device.type, enabled=False):
        for token in range(math.prod(source_shape[:-1])):
            query_vector = _route(None if latest is None else latest[token], query,
                                  None if query_input is None else query_input[token],
                                  query_offset, rank, dtype, first.device, eps)
            scores = []
            token_values = []
            for index, (source, transform) in enumerate(zip(sources, transforms)):
                value = source[token]
                key_vector = _route(value, transform,
                                    None if key_inputs is None else key_inputs[index][token],
                                    width - rank, rank, dtype, first.device, eps)
                scores.append(torch.dot(key_vector, query_vector) * scale)
                token_values.append(value)
            probabilities = torch.softmax(torch.stack(scores), dim=0)
            outputs.append(torch.mv(torch.stack(token_values).mT, probabilities))
    return torch.stack(outputs).reshape(source_shape).to(dtype=first.dtype)
