"""Native Triton inference for block IDLR with an already-normalized query."""

import math
from numbers import Real

import torch
import triton
import triton.language as tl

__all__ = ["infer_prefix", "infer_merge"]


@triton.jit
def _load_query(query, token, rank_lane, R: tl.constexpr,
                Q_ROW: tl.constexpr, Q_COL: tl.constexpr):
    return tl.load(query + token * Q_ROW + rank_lane * Q_COL,
                   rank_lane < R, other=0.).to(tl.float32)


@triton.jit
def _load_affine(gain, bias, lane, R: tl.constexpr, GAIN_MODE: tl.constexpr,
                 GAIN_LITERAL: tl.constexpr, GAIN_STRIDE: tl.constexpr,
                 BIAS_STRIDE: tl.constexpr):
    valid = lane < R
    if GAIN_MODE == 0:
        a = GAIN_LITERAL
    elif GAIN_MODE == 1:
        a = tl.load(gain).to(tl.float32)
    else:
        a = tl.load(gain + lane * GAIN_STRIDE, valid, other=0.).to(tl.float32)
    b = tl.load(bias + lane * BIAS_STRIDE, valid, other=0.).to(tl.float32)
    return a, b


@triton.jit
def _key_score(row, query, gain, bias, lane, D: tl.constexpr, R: tl.constexpr,
               COL: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
    valid = lane < R
    tail = tl.load(row + (D - R + lane) * COL, valid, other=0.).to(tl.float32)
    inner = tl.where(valid, bias + gain * tail, 0.)
    unit = inner * tl.rsqrt(tl.sum(inner * inner, 0) / R + EPS)
    return tl.sum(tl.where(valid, unit * query, 0.), 0) * SCALE


@triton.jit
def _prefix(
    history, query, gain, bias, mixed, logsumexp,
    S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    H_SOURCE: tl.constexpr, H_ROW: tl.constexpr, H_COL: tl.constexpr,
    Q_ROW: tl.constexpr, Q_COL: tl.constexpr,
    GAIN_MODE: tl.constexpr, GAIN_LITERAL: tl.constexpr, GAIN_STRIDE: tl.constexpr,
    BIAS_STRIDE: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    BD: tl.constexpr, BR: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    width = tl.arange(0, BD).to(tl.int64)
    if S == 0:
        result = tl.full((BD,), 0., tl.float32)
        lse = tl.full((), -float("inf"), tl.float32)
    else:
        rank = tl.arange(0, BR).to(tl.int64)
        q = _load_query(query, token, rank, R, Q_ROW, Q_COL)
        a, b = _load_affine(gain, bias, rank, R, GAIN_MODE, GAIN_LITERAL,
                            GAIN_STRIDE, BIAS_STRIDE)
        maximum = tl.full((), -float("inf"), tl.float32)
        denominator = tl.full((), 0., tl.float32)
        numerator = tl.full((BD,), 0., tl.float32)
        for source in range(S):
            row = history + source.to(tl.int64) * H_SOURCE + token * H_ROW
            score = _key_score(row, q, a, b, rank, D, R, H_COL, EPS, SCALE)
            next_max = tl.maximum(maximum, score, propagate_nan=tl.PropagateNan.ALL)
            previous = tl.exp(maximum - next_max)
            weight = tl.exp(score - next_max)
            values = tl.load(row + width * H_COL, width < D, other=0.).to(tl.float32)
            numerator = previous * numerator + weight * values
            denominator = previous * denominator + weight
            maximum = next_max
        result = numerator / denominator
        lse = maximum + tl.log(denominator)
    tl.store(mixed + token * D + width, result, width < D)
    tl.store(logsumexp + token, lse)


@triton.jit
def _merge(
    mixed, logsumexp, partial, query, gain, bias, output,
    D: tl.constexpr, R: tl.constexpr,
    M_ROW: tl.constexpr, M_COL: tl.constexpr, L_STRIDE: tl.constexpr,
    P_ROW: tl.constexpr, P_COL: tl.constexpr, Q_ROW: tl.constexpr, Q_COL: tl.constexpr,
    GAIN_MODE: tl.constexpr, GAIN_LITERAL: tl.constexpr, GAIN_STRIDE: tl.constexpr,
    BIAS_STRIDE: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    BD: tl.constexpr, BR: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    width = tl.arange(0, BD).to(tl.int64)
    rank = tl.arange(0, BR).to(tl.int64)
    q = _load_query(query, token, rank, R, Q_ROW, Q_COL)
    a, b = _load_affine(gain, bias, rank, R, GAIN_MODE, GAIN_LITERAL,
                        GAIN_STRIDE, BIAS_STRIDE)
    row = partial + token * P_ROW
    live_score = _key_score(row, q, a, b, rank, D, R, P_COL, EPS, SCALE)
    past_score = tl.load(logsumexp + token * L_STRIDE)
    maximum = tl.maximum(past_score, live_score, propagate_nan=tl.PropagateNan.ALL)
    past_mass = tl.exp(past_score - maximum)
    live_mass = tl.exp(live_score - maximum)
    inverse = 1. / (past_mass + live_mass)
    past = tl.load(mixed + token * M_ROW + width * M_COL, width < D, other=0.)
    live = tl.load(row + width * P_COL, width < D, other=0.).to(tl.float32)
    result = (past_mass * inverse) * past + (live_mass * inverse) * live
    tl.store(output + token * D + width, result, width < D)


_VALUE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _validate_tensor(value, name, ndim, dtypes, device=None):
    if not isinstance(value, torch.Tensor) or value.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional tensor")
    if value.dtype not in dtypes:
        raise TypeError(f"{name} has unsupported dtype {value.dtype}")
    if not value.is_cuda or (device is not None and value.device != device):
        raise ValueError(f"{name} must be on the same CUDA device as the values")


def _setup(values, q, key_gain, key_bias, eps, scale):
    n, d = values.shape[-2:]
    device = values.device
    _validate_tensor(q, "q", 2, (torch.float32,), device)
    r = q.shape[-1]
    if q.shape[0] != n or not 1 <= r <= d:
        raise ValueError("q must have shape [N,R] with 1 <= R <= D")
    _validate_tensor(key_bias, "key_bias", 1, _VALUE_DTYPES, device)
    if key_bias.shape != (r,):
        raise ValueError("key_bias must have shape [R]")
    if isinstance(key_gain, Real) and not isinstance(key_gain, bool):
        if not math.isfinite(key_gain):
            raise ValueError("literal key_gain must be finite")
        gain, mode, literal, gain_stride = key_bias, 0, float(key_gain), 0
    elif isinstance(key_gain, torch.Tensor) and key_gain.ndim in (0, 1):
        _validate_tensor(key_gain, "key_gain", key_gain.ndim, _VALUE_DTYPES, device)
        if key_gain.numel() == 1:
            gain, mode, literal, gain_stride = key_gain, 1, 0., 0
        elif key_gain.shape == (r,):
            gain, mode, literal, gain_stride = key_gain, 2, 0., key_gain.stride(0)
        else:
            raise ValueError("key_gain must be scalar or have shape [R]")
    else:
        raise TypeError("key_gain must be a real scalar or a scalar/vector tensor")
    for value, name in ((eps, "eps"), (scale, "scale")):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite real scalar")
    if eps <= 0:
        raise ValueError("eps must be positive")

    bd, br = triton.next_power_of_2(d), triton.next_power_of_2(r)
    warps = 4 if bd <= 2048 else 8 if bd <= 8192 else 16
    return gain, dict(D=d, R=r, Q_ROW=q.stride(0), Q_COL=q.stride(1),
                      GAIN_MODE=mode, GAIN_LITERAL=literal, GAIN_STRIDE=gain_stride,
                      BIAS_STRIDE=key_bias.stride(0), EPS=float(eps), SCALE=float(scale),
                      BD=bd, BR=br, num_warps=warps, enable_fp_fusion=False)


def infer_prefix(history, q, key_gain, key_bias, eps, scale):
    """Return FP32 normalized history mix [N,D] and log normalizer [N].

    History is source-major CUDA [S,N,D]. q is already normalized CUDA FP32
    [N,R]. Keys use RMSNorm(key_bias + key_gain * value[..., -R:]).
    An empty history returns the online identity (zeros, negative infinity).
    """
    _validate_tensor(history, "history", 3, _VALUE_DTYPES)
    gain, options = _setup(history, q, key_gain, key_bias, eps, scale)
    s, n, d = history.shape
    mixed = torch.empty((n, d), device=history.device, dtype=torch.float32)
    lse = torch.empty((n,), device=history.device, dtype=torch.float32)
    if n:
        hs, hr, hc = history.stride()
        with torch.cuda.device(history.device):
            _prefix[(n,)](history, q, gain, key_bias, mixed, lse, S=s,
                          H_SOURCE=hs, H_ROW=hr, H_COL=hc, **options)
    return mixed, lse


def infer_merge(mixed, lse, partial, q, key_gain, key_bias, eps, scale):
    """Merge one current partial into the supplied history state, returning BF16."""
    _validate_tensor(partial, "partial", 2, _VALUE_DTYPES)
    _validate_tensor(mixed, "mixed", 2, (torch.float32,), partial.device)
    _validate_tensor(lse, "lse", 1, (torch.float32,), partial.device)
    n, d = partial.shape
    if mixed.shape != partial.shape or lse.shape != (n,):
        raise ValueError("mixed and lse must have shapes [N,D] and [N]")
    gain, options = _setup(partial, q, key_gain, key_bias, eps, scale)
    output = torch.empty((n, d), device=partial.device, dtype=torch.bfloat16)
    if n:
        mr, mc = mixed.stride()
        pr, pc = partial.stride()
        with torch.cuda.device(partial.device):
            _merge[(n,)](mixed, lse, partial, q, gain, key_bias, output,
                         M_ROW=mr, M_COL=mc, L_STRIDE=lse.stride(0), P_ROW=pr, P_COL=pc,
                         **options)
    return output
