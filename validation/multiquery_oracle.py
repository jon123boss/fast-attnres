"""Independent dense/selected AttnRes equations and analytic first derivatives.

This validation-only module does not import the public API or Triton kernels.
It deliberately materializes tensors and is not a production implementation.
BF16 inputs are converted to FP32 *before* routing, value accumulation, and
selected query-bank accumulation.  Outputs and individual input-edge gradients
are rounded to the storage dtype once.  FP32 and FP64 inputs are also accepted
here; FP64 permits genuine finite differences, and does not broaden the
production CUDA/BF16 contract.

With token axes flattened to N, let t[s,n,r] = v[s,n,D-R+r],
a = rsqrt(mean(t**2) + eps), k = a*t, and g = dL/dh.  For dense reads:

    p[m,s,n] = softmax_s(scale * dot(k[s,n], q[m]))
    h[m,n,d] = sum_s p[m,s,n] * v[s,n,d]
    z[m,s,n] = p[m,s,n] * dot(g[m,n], v[s,n] - h[m,n])
    dq[m,r]  = scale * sum_(s,n) z[m,s,n] * k[s,n,r]
    dk[s,n,r] = scale * sum_m z[m,s,n] * q[m,r]
    dt = a * (dk - k * mean_r(dk*k))
    dv[s,n,d] = sum_m p[m,s,n] * g[m,n,d]
    dv[..., D-R:] += dt

The mean in the RMSNorm derivative divides by R, including when R == D.
The unrounded FP32/FP64 mixture is used in z.  Using a BF16 saved output there
changes the derivative.  Selected reads replace m by each token's slot k and
sum dq[n,k] into the selected bank row, including repeated IDs.

Analytic backward helpers return one gradient per *input edge*, preserving
list/tuple containers.  Repeated objects must subsequently be folded by their
producer graph.  Distinct objects that alias storage remain distinct edges;
the helpers never deduplicate by pointer or by tensor equality.
"""

from __future__ import annotations

import math
from numbers import Real

import torch

_EPS = 2**-23
_DTYPES = (torch.bfloat16, torch.float32, torch.float64)
_LAYOUTS = ("query_major", "token_major")


def _numeric_options(eps, scale):
    for name, value in (("eps", eps), ("scale", scale)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real scalar")
        if not math.isfinite(float(value)) or (name == "eps" and value <= 0):
            raise ValueError(f"{name} must be finite" + (" and positive" if name == "eps" else ""))


def _pack_values(values):
    if isinstance(values, torch.Tensor):
        if values.ndim < 2:
            raise ValueError("packed values must have shape [S,...,D]")
        packed = values
    else:
        if not isinstance(values, (tuple, list)):
            raise TypeError("values must be a tensor or a list/tuple of tensors")
        if not 1 <= len(values) <= 129:
            raise ValueError("supported source count is 1<=S<=129")
        if any(not isinstance(value, torch.Tensor) for value in values):
            raise TypeError("all values must be tensors")
        first = values[0]
        if first.ndim < 1 or any(value.shape != first.shape for value in values):
            raise ValueError("all source tensors must have the same shape [...,D]")
        if any(value.dtype != first.dtype or value.device != first.device for value in values):
            raise TypeError("all sources must have the same dtype and device")
        # Packing is intentional in this independent validation reference only.
        packed = torch.stack(tuple(values))
    if not 1 <= packed.shape[0] <= 129 or not 1 <= packed.shape[-1] <= 8192:
        raise ValueError("supported envelope is 1<=S<=129 and 1<=D<=8192")
    if any(size < 1 for size in packed.shape):
        raise ValueError("source dimensions must be positive")
    if packed.dtype not in _DTYPES:
        raise TypeError("validation inputs must use BF16, FP32, or FP64 storage")
    return packed


def _pack_queries(queries):
    if isinstance(queries, torch.Tensor):
        packed = queries
    else:
        if not isinstance(queries, (tuple, list)):
            raise TypeError("queries must be a tensor or a list/tuple of tensors")
        if not 1 <= len(queries) <= 16:
            raise ValueError("supported query count is 1<=M<=16")
        if any(not isinstance(query, torch.Tensor) for query in queries):
            raise TypeError("all queries must be tensors")
        first = queries[0]
        if first.ndim != 1 or any(query.shape != first.shape for query in queries):
            raise ValueError("query sequences must contain equally sized [R] tensors")
        if any(query.dtype != first.dtype or query.device != first.device for query in queries):
            raise TypeError("all queries must have the same dtype and device")
        packed = torch.stack(tuple(queries))
    if packed.ndim != 2 or not 1 <= packed.shape[0] <= 16:
        raise ValueError("queries must have shape [M,R] with 1<=M<=16")
    return packed


def _check_query(packed, queries):
    if queries.ndim != 2 or queries.shape[0] < 1:
        raise ValueError("queries/query_bank must have shape [M,R] or [E,R]")
    if not 1 <= queries.shape[-1] <= packed.shape[-1]:
        raise ValueError("query rank must satisfy 1<=R<=D")
    if queries.dtype != packed.dtype or queries.device != packed.device:
        raise TypeError("queries and values must have the same dtype and device")


def _accumulation_dtype(tensor):
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _values_and_keys(packed, rank, eps):
    value = packed.to(_accumulation_dtype(packed)).reshape(packed.shape[0], -1, packed.shape[-1])
    tail = value[..., -rank:]
    inv_rms = torch.rsqrt(tail.square().mean(-1, keepdim=True) + eps)
    return value, tail * inv_rms, inv_rms


def _dense_state(packed, queries, eps, scale):
    value, key, inv_rms = _values_and_keys(packed, queries.shape[-1], eps)
    query = queries.to(value.dtype)
    logits = torch.einsum("snr,mr->msn", key, query) * scale
    probability = logits.softmax(dim=1)
    mixture = torch.einsum("msn,snd->mnd", probability, value)
    return value, key, inv_rms, query, probability, mixture


def _dense_output(mixture, packed, output_layout):
    leading = tuple(packed.shape[1:-1])
    count, _, width = mixture.shape
    if output_layout == "query_major":
        return mixture.reshape(count, *leading, width).to(packed.dtype)
    return mixture.permute(1, 0, 2).reshape(*leading, count, width).to(packed.dtype)


def _check_layout(output_layout):
    if output_layout not in _LAYOUTS:
        raise ValueError("output_layout must be 'query_major' or 'token_major'")


def multiquery_oracle(values, queries, *, eps=_EPS, scale=1.0, output_layout="query_major"):
    """Differentiable independent dense reference; accepts packed/list/tuple inputs."""
    _numeric_options(eps, scale)
    _check_layout(output_layout)
    packed = _pack_values(values)
    query = _pack_queries(queries)
    _check_query(packed, query)
    with torch.autocast(device_type=packed.device.type, enabled=False):
        *_, mixture = _dense_state(packed, query, eps, scale)
        return _dense_output(mixture, packed, output_layout)


def _selected_inputs(values, query_bank, selected_ids, eps, scale):
    _numeric_options(eps, scale)
    packed = _pack_values(values)
    if not isinstance(query_bank, torch.Tensor):
        raise TypeError("query_bank must be a tensor")
    _check_query(packed, query_bank)
    if not isinstance(selected_ids, torch.Tensor):
        raise TypeError("selected_ids must be a tensor")
    if selected_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("selected_ids must use int32 or int64 storage")
    if selected_ids.device != packed.device:
        raise TypeError("selected_ids must be on the values device")
    if (selected_ids.ndim != packed.ndim - 1
            or selected_ids.shape[:-1] != packed.shape[1:-1]
            or not 1 <= selected_ids.shape[-1] <= 16):
        raise ValueError("selected_ids must have shape [...,K] with 1<=K<=16")
    # This is a CPU/GPU reference, not a compile boundary.  Production checks
    # are asynchronous/device-side and must not copy indices to the host.
    if bool((selected_ids < 0).any()) or bool((selected_ids >= query_bank.shape[0]).any()):
        raise ValueError("selected_ids must be in [0,E)")
    return packed, selected_ids.reshape(-1, selected_ids.shape[-1]).long()


def _selected_state(packed, query_bank, ids, eps, scale):
    value, key, inv_rms = _values_and_keys(packed, query_bank.shape[-1], eps)
    # Cast BEFORE gathering, so repeated-slot bank gradients accumulate in
    # FP32 rather than rounding each slot gradient to BF16 before scattering.
    query = query_bank.to(value.dtype)[ids]
    logits = torch.einsum("snr,nkr->nks", key, query) * scale
    probability = logits.softmax(dim=-1)
    mixture = torch.einsum("nks,snd->nkd", probability, value)
    return value, key, inv_rms, query, probability, mixture


def selected_oracle(values, query_bank, selected_ids, *, eps=_EPS, scale=1.0):
    """Compute only the requested per-token bank queries; output [...,K,D]."""
    packed, ids = _selected_inputs(values, query_bank, selected_ids, eps, scale)
    with torch.autocast(device_type=packed.device.type, enabled=False):
        *_, mixture = _selected_state(packed, query_bank, ids, eps, scale)
        return mixture.reshape(*packed.shape[1:-1], ids.shape[-1], packed.shape[-1]).to(packed.dtype)


def _edge_gradients(gradient, original):
    if isinstance(original, torch.Tensor):
        return gradient.reshape(original.shape).to(original.dtype)
    result = [part.reshape(value.shape).to(value.dtype) for part, value in zip(gradient, original)]
    return tuple(result) if isinstance(original, tuple) else result


def _check_upstream(gradient, expected_shape, packed):
    if not isinstance(gradient, torch.Tensor) or tuple(gradient.shape) != tuple(expected_shape):
        raise ValueError(f"grad_output must have shape {tuple(expected_shape)}")
    if gradient.device != packed.device or gradient.dtype != packed.dtype:
        raise TypeError("grad_output must have the output's dtype and device")


@torch.no_grad()
def multiquery_backward(
    values, queries, grad_output, *, eps=_EPS, scale=1.0, output_layout="query_major"
):
    """Analytic first derivative, returning (dvalues, dqueries) per input edge.

    This helper does not invoke autograd.  It returns derivatives for all edges
    irrespective of requires_grad; a caller can select the required subset.
    """
    _numeric_options(eps, scale)
    _check_layout(output_layout)
    packed = _pack_values(values)
    query_matrix = _pack_queries(queries)
    _check_query(packed, query_matrix)
    count, rank = query_matrix.shape
    leading, width = tuple(packed.shape[1:-1]), packed.shape[-1]
    shape = (count, *leading, width) if output_layout == "query_major" else (*leading, count, width)
    _check_upstream(grad_output, shape, packed)
    with torch.autocast(device_type=packed.device.type, enabled=False):
        value, key, inv_rms, query, probability, _ = _dense_state(
            packed, query_matrix, eps, scale
        )
        gradient = grad_output if output_layout == "query_major" else grad_output.movedim(-2, 0)
        gradient = gradient.to(value.dtype).reshape(count, -1, width)
        value_dot = torch.einsum("mnd,snd->msn", gradient, value)
        # Equivalent to dot(g, h), with no rounded output dependency.  This
        # order also leaves the S=1 routing derivative exactly zero.
        output_dot = (probability * value_dot).sum(dim=1)
        dlogit = probability * (value_dot - output_dot[:, None, :])
        dquery = torch.einsum("msn,snr->mr", dlogit, key) * scale
        dkey = torch.einsum("msn,mr->snr", dlogit, query) * scale
        dtail = inv_rms * (dkey - key * (dkey * key).mean(-1, keepdim=True))
        dvalue = torch.einsum("msn,mnd->snd", probability, gradient)
        dvalue[..., -rank:] += dtail
    return _edge_gradients(dvalue, values), _edge_gradients(dquery, queries)


@torch.no_grad()
def selected_backward(values, query_bank, selected_ids, grad_output, *, eps=_EPS, scale=1.0):
    """Analytic selected derivative; repeated IDs sum, unused bank rows are zero.

    The explicit per-bank-row masked reduction is intentionally simple and
    race-free.  Its O(E*N*K*R) validation cost is not a proposed production
    bank-reduction algorithm.  Only selected queries are evaluated forward.
    """
    packed, ids = _selected_inputs(values, query_bank, selected_ids, eps, scale)
    shape = (*packed.shape[1:-1], ids.shape[-1], packed.shape[-1])
    _check_upstream(grad_output, shape, packed)
    with torch.autocast(device_type=packed.device.type, enabled=False):
        value, key, inv_rms, query, probability, mixture = _selected_state(
            packed, query_bank, ids, eps, scale
        )
        gradient = grad_output.to(value.dtype).reshape_as(mixture)
        value_dot = torch.einsum("nkd,snd->nks", gradient, value)
        output_dot = (probability * value_dot).sum(dim=-1)
        dlogit = probability * (value_dot - output_dot[..., None])
        dquery = torch.einsum("nks,snr->nkr", dlogit, key) * scale
        dkey = torch.einsum("nks,nkr->snr", dlogit, query) * scale
        dtail = inv_rms * (dkey - key * (dkey * key).mean(-1, keepdim=True))
        dvalue = torch.einsum("nks,nkd->snd", probability, gradient)
        dvalue[..., -query_bank.shape[-1]:] += dtail
        flat_ids, flat_dquery = ids.reshape(-1), dquery.reshape(-1, query_bank.shape[-1])
        dbank = torch.stack([
            torch.where((flat_ids == expert)[:, None], flat_dquery, 0).sum(dim=0)
            for expert in range(query_bank.shape[0])
        ])
    return _edge_gradients(dvalue, values), dbank.to(query_bank.dtype)


# Both naming orders are convenient for benchmark/qualification integrations.
oracle_multi = multiquery_oracle
oracle_selected = selected_oracle

__all__ = [
    "multiquery_oracle", "selected_oracle", "multiquery_backward", "selected_backward",
    "oracle_multi", "oracle_selected",
]
