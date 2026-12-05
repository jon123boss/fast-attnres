"""Opt-in inference-only multiquery kernels. No training checkpoint allocation.
Derived from the training forward kernels. Native qualification required.
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl
from .multiquery import (_policy, _geometry, _prepare_sources, _value_pointer,
                         _query_rows, _routing_stats_kernel)

@triton.jit
def _online_inference_kernel(
    values, queries, ids, output,
    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    M: tl.constexpr, E: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    BD: tl.constexpr, BR: tl.constexpr, BM: tl.constexpr,
    LIST: tl.constexpr, SELECTED: tl.constexpr, QUERY_MAJOR: tl.constexpr,
    SS: tl.constexpr, RS: tl.constexpr, FS: tl.constexpr, UNIFORM: tl.constexpr,
    QS: tl.constexpr, QR: tl.constexpr, FUSE: tl.constexpr,
    VALUE_DTYPE: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    m = tile * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    if FUSE:
        r = tl.arange(0, BR) - (D - R)
        rmask = (r >= 0) & (r < R)
    else:
        r = tl.arange(0, BR)
        rmask = r < R
    qrows, valid = _query_rows(ids, n, m, M, E, SELECTED)
    q = tl.load(queries + qrows[:, None] * QS + r[None, :].to(tl.int64) * QR,
                valid[:, None] & rmask[None, :], other=0).to(tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)
    for s in range(S):
        ptr, stride = _value_pointer(values, s, n, LIST, SS, RS, FS, UNIFORM, VALUE_DTYPE)
        v = tl.load(ptr + d.to(tl.int64) * stride, d < D, other=0).to(tl.float32)
        if FUSE:
            tail = tl.where(rmask, v, 0.)
        else:
            tail = tl.load(ptr + (D - R + r).to(tl.int64) * stride,
                           rmask, other=0).to(tl.float32)
        rho = tl.rsqrt(tl.sum(tail * tail, 0) / R + EPS)
        key = tail * rho
        score = tl.sum(q * key[None, :], 1) * SCALE
        new_max = tl.maximum(maximum, score)
        old_scale = tl.exp(maximum - new_max)
        weight = tl.exp(score - new_max)
        denom = denom * old_scale + weight
        acc = acc * old_scale[:, None] + weight[:, None] * v[None, :]
        maximum = new_max
    result = acc / denom[:, None]
    if QUERY_MAJOR:
        out_ptr = output + (m[:, None] * N + n) * D + d[None, :]
    else:
        out_ptr = output + (n * M + m[:, None]) * D + d[None, :]
    tl.store(out_ptr, result, (m[:, None] < M) & (d[None, :] < D))


@triton.jit
def _inference_logits_kernel(
    values, queries, ids, logits,
    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    M: tl.constexpr, E: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    BR: tl.constexpr, LIST: tl.constexpr, SELECTED: tl.constexpr,
    SS: tl.constexpr, RS: tl.constexpr, FS: tl.constexpr, UNIFORM: tl.constexpr,
    QS: tl.constexpr, QR: tl.constexpr, VALUE_DTYPE: tl.constexpr,
):
    # A source/token owner keeps its normalized key resident while processing
    # query rows serially.  No M*R query matrix or M*D outputs are resident.
    n = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    r = tl.arange(0, BR)
    ptr, stride = _value_pointer(values, s, n, LIST, SS, RS, FS, UNIFORM, VALUE_DTYPE)
    tail = tl.load(ptr + (D - R + r).to(tl.int64) * stride, r < R, other=0).to(tl.float32)
    rho = tl.rsqrt(tl.sum(tail * tail, 0) / R + EPS)
    key = tail * rho
    for m in range(M):
        qrow, valid = _query_rows(ids, n, m, M, E, SELECTED)
        q = tl.load(queries + qrow * QS + r.to(tl.int64) * QR,
                    valid & (r < R), other=0).to(tl.float32)
        score = tl.sum(key * q, 0) * SCALE
        tl.store(logits + (s * N + n) * M + m, score)


@triton.jit
def _inference_mix_kernel(
    values, logits, stats, output,
    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, M: tl.constexpr,
    BD: tl.constexpr, BM: tl.constexpr, LIST: tl.constexpr, QUERY_MAJOR: tl.constexpr,
    SS: tl.constexpr, RS: tl.constexpr, FS: tl.constexpr, UNIFORM: tl.constexpr,
    VALUE_DTYPE: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    m = tl.arange(0, BM)
    maximum = tl.load(stats + n * M + m, m < M, other=0.)
    inverse = tl.load(stats + N * M + n * M + m, m < M, other=0.)
    acc = tl.zeros((BM, BD), tl.float32)
    for s in range(S):
        ptr, stride = _value_pointer(values, s, n, LIST, SS, RS, FS, UNIFORM, VALUE_DTYPE)
        v = tl.load(ptr + d.to(tl.int64) * stride, d < D, other=0).to(tl.float32)
        score = tl.load(logits + (s * N + n) * M + m, m < M, other=0.)
        p = tl.exp(score - maximum) * inverse
        acc += p[:, None] * v[None, :]
    mask = (m[:, None] < M) & (d[None, :] < D)
    if QUERY_MAJOR:
        ptr_out = output + (m[:, None] * N + n) * D + d[None, :]
    else:
        ptr_out = output + (n * M + m[:, None]) * D + d[None, :]
    tl.store(ptr_out, acc, mask)


def inference(sources, queries, selected_ids, packed, eps, scale, strategy, output_layout):
    shape, n, s, d, r, m = _geometry(sources, queries, selected_ids, packed)
    policy = _policy(d, r, m, strategy)
    selected = selected_ids is not None
    ids = selected_ids.contiguous() if selected else queries
    value, _, fields, source_keepalive = _prepare_sources(sources, packed)
    query_major = output_layout == "query_major"
    out_shape = (m, *shape) if query_major else (*shape[:-1], m, d)
    output = torch.empty(out_shape, dtype=queries.dtype, device=queries.device)
    options = dict(num_warps=policy["num_warps"], num_stages=policy["num_stages"])
    common = dict(N=n, S=s, D=d, R=r, M=m, E=queries.shape[0], EPS=eps, SCALE=scale,
                  SELECTED=selected, QS=queries.stride(0), QR=queries.stride(1), **fields)
    if policy["strategy"] in ("online", "tiled"):
        # Narrow key reductions otherwise require a replicated cross-warp
        # layout conversion for the online state. Keep them within one warp.
        options["num_warps"] = policy["online_forward_warps"]
        _online_inference_kernel[(n, triton.cdiv(m, policy["query_tile"]))](
            value, queries, ids, output,
            BD=policy["block_d"], BR=policy["block_r"], BM=policy["query_tile"],
            FUSE=policy["fuse_key_value"], QUERY_MAJOR=query_major, **common, **options)
    else:
        logits = torch.empty((s, n, m), dtype=torch.float32, device=queries.device)
        stats = torch.empty((2, n, m), dtype=torch.float32, device=queries.device)
        _inference_logits_kernel[(n, s)](
            value, queries, ids, logits, BR=triton.next_power_of_2(r), **common, **options)
        _routing_stats_kernel[(n,)](
            logits, stats, N=n, S=s, M=m, BS=triton.next_power_of_2(s),
            BM=triton.next_power_of_2(m), **options)
        _inference_mix_kernel[(n, triton.cdiv(d, policy["value_tile"]))](
            value, logits, stats, output, N=n, S=s, D=d, M=m,
            BD=policy["value_tile"], BM=triton.next_power_of_2(m), QUERY_MAJOR=query_major,
            **fields, **options)
    del source_keepalive  # All consuming launches are now enqueued on this stream.
    return output
