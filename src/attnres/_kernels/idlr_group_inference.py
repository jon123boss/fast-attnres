"""Grouped block-IDLR prefix inference with source loads shared across readers."""

import math
from numbers import Real

import torch
import triton
import triton.language as tl

__all__ = ["infer_group_prefix"]


@triton.jit
def _read_query_affine(
    queries, gain, bias, reader, lane, token,
    B: tl.constexpr, R: tl.constexpr,
    QB: tl.constexpr, QN: tl.constexpr, QR: tl.constexpr,
    G_LITERAL: tl.constexpr, G_VALUE: tl.constexpr, GB: tl.constexpr, GR: tl.constexpr,
    BB: tl.constexpr, BR_STRIDE: tl.constexpr,
):
    valid = (reader[:, None] < B) & (lane[None, :] < R)
    q = tl.load(queries + reader[:, None] * QB + token * QN + lane[None, :] * QR,
                valid, other=0.).to(tl.float32)
    if G_LITERAL:
        a = G_VALUE
    else:
        a = tl.load(gain + reader[:, None] * GB + lane[None, :] * GR,
                    valid, other=0.).to(tl.float32)
    b = tl.load(bias + reader[:, None] * BB + lane[None, :] * BR_STRIDE,
                valid, other=0.).to(tl.float32)
    return q, a, b


@triton.jit
def _score_row(row, q, a, b, lane, D: tl.constexpr, R: tl.constexpr, HD: tl.constexpr,
               EPS: tl.constexpr, SCALE: tl.constexpr):
    valid = lane < R
    # Broadcast one history tail across the per-read affine transforms.
    tail = tl.load(row + (D - R + lane) * HD, valid, other=0.).to(tl.float32)
    inner = tl.where(valid[None, :], a * tail[None, :] + b, 0.)
    inv_rms = tl.rsqrt(tl.sum(inner * inner, 1) / R + EPS)
    products = tl.where(valid[None, :], inner * inv_rms[:, None] * q, 0.)
    return tl.sum(products, 1) * SCALE


@triton.jit
def _source_row(history, source, token, S: tl.constexpr, HS: tl.constexpr, HN: tl.constexpr,
                SOURCE_LIST: tl.constexpr):
    if SOURCE_LIST:
        pointer = history[0]
        for i in tl.static_range(1, S):
            pointer = tl.where(source == i, history[i], pointer)
        return pointer + token * HN
    else:
        return history[0] + source * HS + token * HN


@triton.jit
def _score_decode(
    H0, H1, H2, H3, H4, H5, H6, H7,
    H8, H9, H10, H11, H12, H13, H14, H15, queries, gain, bias, scores,
    S: tl.constexpr, N: tl.constexpr, D: tl.constexpr, R: tl.constexpr, B: tl.constexpr,
    HS: tl.constexpr, HN: tl.constexpr, HD: tl.constexpr, SOURCE_LIST: tl.constexpr,
    QB: tl.constexpr, QN: tl.constexpr, QR: tl.constexpr,
    G_LITERAL: tl.constexpr, G_VALUE: tl.constexpr, GB: tl.constexpr, GR: tl.constexpr,
    BB: tl.constexpr, BR_STRIDE: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    TB: tl.constexpr, TR: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64)
    source, token = index // N, index % N
    reader = tl.program_id(1).to(tl.int64) * TB + tl.arange(0, TB)
    lane = tl.arange(0, TR).to(tl.int64)
    q, a, b = _read_query_affine(
        queries, gain, bias, reader, lane, token, B, R, QB, QN, QR,
        G_LITERAL, G_VALUE, GB, GR, BB, BR_STRIDE)
    row = _source_row((H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15),
                      source, token, S, HS, HN, SOURCE_LIST)
    score = _score_row(row, q, a, b, lane, D, R, HD, EPS, SCALE)
    tl.store(scores + source * N * B + token * B + reader, score, reader < B)


@triton.jit
def _mix_history(
    H0, H1, H2, H3, H4, H5, H6, H7,
    H8, H9, H10, H11, H12, H13, H14, H15, queries, gain, bias, scores, mixed, lse,
    S: tl.constexpr, N: tl.constexpr, D: tl.constexpr, R: tl.constexpr, B: tl.constexpr,
    HS: tl.constexpr, HN: tl.constexpr, HD: tl.constexpr, SOURCE_LIST: tl.constexpr,
    QB: tl.constexpr, QN: tl.constexpr, QR: tl.constexpr,
    G_LITERAL: tl.constexpr, G_VALUE: tl.constexpr, GB: tl.constexpr, GR: tl.constexpr,
    BB: tl.constexpr, BR_STRIDE: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    TB: tl.constexpr, TR: tl.constexpr, TD: tl.constexpr, PRECOMPUTED: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64)
    tile = index // N
    token = index % N
    reader = tl.program_id(1).to(tl.int64) * TB + tl.arange(0, TB)
    features = tile * TD + tl.arange(0, TD).to(tl.int64)
    if S == 0:
        result = tl.full((TB, TD), 0., tl.float32)
        normalizer = tl.full((TB,), -float("inf"), tl.float32)
    else:
        if not PRECOMPUTED:
            lane = tl.arange(0, TR).to(tl.int64)
            q, a, b = _read_query_affine(
                queries, gain, bias, reader, lane, token, B, R, QB, QN, QR,
                G_LITERAL, G_VALUE, GB, GR, BB, BR_STRIDE)
        maximum = tl.full((TB,), -float("inf"), tl.float32)
        denom = tl.full((TB,), 0., tl.float32)
        accum = tl.full((TB, TD), 0., tl.float32)
        for source in range(S):
            source64 = source.to(tl.int64)
            row = _source_row((H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15),
                              source64, token, S, HS, HN, SOURCE_LIST)
            if PRECOMPUTED:
                score = tl.load(scores + source64 * N * B + token * B + reader,
                                reader < B, other=0.)
            else:
                score = _score_row(row, q, a, b, lane, D, R, HD, EPS, SCALE)
            next_max = tl.maximum(maximum, score, propagate_nan=tl.PropagateNan.ALL)
            old_weight = tl.exp(maximum - next_max)
            new_weight = tl.exp(score - next_max)
            # The feature vector is loaded once and broadcast across all readers.
            value = tl.load(row + features * HD, features < D, other=0.).to(tl.float32)
            accum = accum * old_weight[:, None] + value[None, :] * new_weight[:, None]
            denom = denom * old_weight + new_weight
            maximum = next_max
        result = accum / denom[:, None]
        normalizer = maximum + tl.log(denom)
    offset = (reader[:, None] * N + token) * D + features[None, :]
    tl.store(mixed + offset, result, (reader[:, None] < B) & (features[None, :] < D))
    if tile == 0:
        tl.store(lse + reader * N + token, normalizer, reader < B)


_FLOATS = (torch.bfloat16, torch.float16, torch.float32)


def _tensor(value, name, dtypes, device=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.dtype not in dtypes:
        raise TypeError(f"{name} has unsupported dtype {value.dtype}")
    if not value.is_cuda or (device is not None and value.device != device):
        raise ValueError(f"{name} must be on the history CUDA device")


def _affine(key_gain, key_bias, device, readers, rank):
    _tensor(key_bias, "key_bias", _FLOATS, device)
    if key_bias.shape == (rank,):
        bias_read, bias_rank = 0, key_bias.stride(0)
    elif key_bias.ndim == 2 and key_bias.shape[0] in (1, readers) and key_bias.shape[1] == rank:
        bias_read, bias_rank = (key_bias.stride(0) if key_bias.shape[0] != 1 else 0,
                                key_bias.stride(1))
    else:
        raise ValueError("key_bias must have shape [B,R], [1,R] or [R]")

    if isinstance(key_gain, Real) and not isinstance(key_gain, bool):
        if not math.isfinite(key_gain):
            raise ValueError("literal key_gain must be finite")
        gain, literal, value, gain_read, gain_rank = key_bias, True, float(key_gain), 0, 0
    else:
        _tensor(key_gain, "key_gain", _FLOATS, device)
        gain, literal, value = key_gain, False, 0.
        if gain.ndim <= 2 and gain.numel() == 1:
            gain_read, gain_rank = 0, 0
        elif gain.shape == (readers,):
            gain_read, gain_rank = gain.stride(0), 0
        elif gain.shape == (rank,):
            gain_read, gain_rank = 0, gain.stride(0)
        elif gain.ndim == 2 and gain.shape[0] in (1, readers) and gain.shape[1] in (1, rank):
            gain_read = gain.stride(0) if gain.shape[0] != 1 else 0
            gain_rank = gain.stride(1) if gain.shape[1] != 1 else 0
        else:
            raise ValueError("key_gain must be scalar or have shape [B], [B,1], [B,R], [1,R] or [R]")
    return gain, dict(G_LITERAL=literal, G_VALUE=value, GB=gain_read, GR=gain_rank,
                      BB=bias_read, BR_STRIDE=bias_rank)


def infer_group_prefix(history, queries, key_gain, key_bias, eps, scale):
    """Return FP32 (mixed[B,N,D], logsumexp[B,N]) for known normalized queries.

    Readers share packed [S,N,D] history or a tuple of up to 16 [N,D] sources. Each key is
    RMSNorm(key_bias[b] + key_gain[b] * history[..., -R:]), scored against
    queries[b] in FP32. Gain can be per-read scalar [B] or vector [B,R].
    Broadcast forms are also accepted. If B == R, a 1D gain is per-reader;
    use [1,R] for a shared rank vector. Empty history writes (0, -inf).
    """
    source_list = isinstance(history, (list, tuple))
    if source_list:
        if not 1 <= len(history) <= 16:
            raise ValueError("expected 1 to 16 history sources")
        history = tuple(history)
        first = history[0]
        _tensor(first, "history", _FLOATS)
        if first.ndim != 2:
            raise ValueError("expected source tensors [N,D]")
        for value in history[1:]:
            _tensor(value, "history", (first.dtype,), first.device)
            if value.shape != first.shape or value.stride() != first.stride():
                raise ValueError("source shapes and strides must match")
        sources, (tokens, width) = len(history), first.shape
        hs, (hn, hd) = 0, first.stride()
        slots = history + (None,) * (16-sources)
    else:
        first = history
        _tensor(history, "history", _FLOATS)
        if history.ndim != 3:
            raise ValueError("expected packed history [S,N,D]")
        sources, tokens, width = history.shape
        hs, hn, hd = history.stride()
        slots = (history,) + (None,) * 15
    _tensor(queries, "queries", (torch.float32,), first.device)
    if queries.ndim != 3:
        raise ValueError("expected queries [B,N,R]")
    readers, query_tokens, rank = queries.shape
    if query_tokens != tokens or not 1 <= rank <= width:
        raise ValueError("queries must have matching N and 1 <= R <= D")
    if readers == 0:
        raise ValueError("queries must contain at least one reader")
    for value, name in ((eps, "eps"), (scale, "scale")):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite real scalar")
    if eps <= 0:
        raise ValueError("eps must be positive")

    gain, affine = _affine(key_gain, key_bias, first.device, readers, rank)
    mixed = torch.empty((readers, tokens, width), device=first.device, dtype=torch.float32)
    lse = torch.empty((readers, tokens), device=first.device, dtype=torch.float32)
    if tokens == 0:
        return mixed, lse
    qb, qn, qr = queries.stride()
    tr = triton.next_power_of_2(rank)
    td_full = triton.next_power_of_2(width)
    # Fit every common B=1/4/8 query group in a CTA. Unusual very wide
    # ranks narrow the reader tile to bound the register footprint.
    tb = triton.next_power_of_2(min(readers, max(1, min(8, 16384 // tr))))
    reader_tiles = triton.cdiv(readers, tb)
    # Short decode exposes source parallelism. Wide prefill avoids keeping
    # B*D accumulators live and uses feature stripes with contiguous stores.
    split = sources > 0 and (tokens <= 16 or tb * td_full > 8192)
    td = min(td_full, 256) if split or tb * td_full > 8192 else td_full
    common = dict(S=sources, N=tokens, D=width, R=rank, B=readers, SOURCE_LIST=source_list, HS=hs, HN=hn, HD=hd,
                  QB=qb, QN=qn, QR=qr, EPS=float(eps), SCALE=float(scale), TB=tb, TR=tr,
                  **affine)
    with torch.cuda.device(first.device):
        if split:
            scores = torch.empty((sources, tokens, readers), device=first.device,
                                 dtype=torch.float32)
            score_warps = 4 if tb * tr <= 4096 else 8
            _score_decode[(sources * tokens, reader_tiles)](
                *slots, queries, gain, key_bias, scores, **common,
                num_warps=score_warps, enable_fp_fusion=False)
        else:
            scores = mixed  # Never accessed by the fused specialization.
        mix_warps = 4 if tb * max(td, tr if not split else 1) <= 4096 else 8
        _mix_history[(tokens * triton.cdiv(width, td), reader_tiles)](
            *slots, queries, gain, key_bias, scores, mixed, lse, **common,
            TD=td, PRECOMPUTED=split, num_warps=mix_warps, enable_fp_fusion=False)
    return mixed, lse
