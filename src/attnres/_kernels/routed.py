"""Fused affine/RMS routing candidates, isolated from the released kernels.

Sliced keys and the current query are transformed in registers.  The forward
uses an online softmax and streams full-width values once (plus a narrow tail
load for R < D).  Backward combines the implicit-key and direct-value derivative
before its single BF16 store.  Parameter gradients use deterministic FP32
partials/reduction, never atomics.  Literal coefficients specialize away.

These launch choices are CPU-interpreted/offline-compiled candidates, not an
H100/B200 performance qualification.  Inference does not allocate or write any
training auxiliaries.  The private launchers accept FP32 CPU tensors under
TRITON_INTERPRET=1; the public API enforces its CUDA BF16 contract.
"""
from __future__ import annotations

import math
from numbers import Real

import torch
import triton
import triton.language as tl

from .multiquery import _prepare_sources, _value_pointer, _gradient_pointer
from .fla_full_sources import _affine_row_stride, _source_pointer_table
from .fixed_tail import _select_source_pointer


@triton.jit
def _feature_offset(index, stride):
    # Casting after multiplication is too late for a legal, large-stride view.
    # Keep lane/reduction indices compact while widening address arithmetic.
    return index.to(tl.int64) * stride


@triton.jit
def _read_pointer(values, source, token, LIST: tl.constexpr, SS: tl.constexpr,
                  RS: tl.constexpr, FS: tl.constexpr, UNIFORM: tl.constexpr,
                  VALUE_DTYPE: tl.constexpr, DIRECT: tl.constexpr,
                  ROW_STRIDES: tl.constexpr, FEATURE_STRIDES: tl.constexpr):
    if DIRECT:
        pointer, stride = _select_source_pointer(values, source, token,
                                                 ROW_STRIDES, FEATURE_STRIDES, len(ROW_STRIDES))
    else:
        pointer, stride = _value_pointer(values, source, token, LIST, SS, RS, FS,
                                         UNIFORM, VALUE_DTYPE)
    return pointer, stride


@triton.jit
def _write_pointer(gradients, source, token, N: tl.constexpr, D: tl.constexpr,
                   LIST: tl.constexpr, VALUE_DTYPE: tl.constexpr, DIRECT: tl.constexpr,
                   SOURCE_COUNT: tl.constexpr):
    if DIRECT:
        pointer, _stride = _select_source_pointer(
            gradients, source, token, (D,) * SOURCE_COUNT, (1,) * SOURCE_COUNT, SOURCE_COUNT)
    else:
        pointer = _gradient_pointer(gradients, source, token, N, D, LIST, VALUE_DTYPE)
    return pointer


def _prepare_routed_sources(sources, packed, gradients=None):
    if not packed and len(sources) <= 8:
        prepared, rows, features, length = _source_pointer_table(sources)
        dtype = tl.bfloat16 if sources[0].dtype == torch.bfloat16 else tl.float32
        fields = dict(LIST=True, SS=0, RS=rows[0], FS=features[0],
                      UNIFORM=len(set(rows)) == 1 and len(set(features)) == 1,
                      VALUE_DTYPE=dtype, DIRECT=True,
                      ROW_STRIDES=rows, FEATURE_STRIDES=features)
        return prepared, tuple(gradients) if gradients is not None else None, fields, prepared
    values, grad, fields, keepalive = _prepare_sources(sources, packed, gradients)
    fields.update(DIRECT=False, ROW_STRIDES=(), FEATURE_STRIDES=())
    return values, grad, fields, keepalive


@triton.jit
def _parameter(parameters, lane, R: tl.constexpr, INDEX: tl.constexpr,
               KINDS: tl.constexpr, CONSTANTS: tl.constexpr):
    if KINDS[INDEX] == 0:
        result = tl.full(lane.shape, CONSTANTS[INDEX], tl.float32)
    elif KINDS[INDEX] == 1:
        result = tl.load(parameters[INDEX]).to(tl.float32) + tl.zeros(lane.shape, tl.float32)
    else:
        result = tl.load(parameters[INDEX] + lane, lane < R, other=0).to(tl.float32)
    return result


@triton.jit
def _transform(z, a, b, c, shift, mask, R: tl.constexpr,
               NORM: tl.constexpr, STATIC: tl.constexpr, EPS: tl.constexpr,
               CENTER_BIAS: tl.constexpr = False):
    if CENTER_BIAS:
        # A shared key bias adds the same scalar to every source logit and
        # cancels analytically in softmax. Center before the dot product to
        # avoid both lost score differences and a spurious cancellation grad.
        # Multiplication, rather than dropping b, retains nonfinite poisoning.
        b = b * 0.
    if STATIC:
        unit = tl.zeros(z.shape, tl.float32)
        rho = tl.full((), 1., tl.float32)
        result = tl.where(mask, b, 0.)
    else:
        x = tl.where(mask, c * z + shift, 0.)
        if NORM:
            rho = tl.rsqrt(tl.sum(x * x, 0) / R + EPS)
        else:
            rho = tl.full((), 1., tl.float32)
        unit = x * rho
        result = tl.where(mask, b + a * unit, 0.)
    return result, unit, rho


@triton.jit
def _transform_backward(grad, z, unit, rho, a, c, mask, R: tl.constexpr,
                        NORM: tl.constexpr, STATIC: tl.constexpr,
                        CENTER_BIAS: tl.constexpr = False):
    grad = tl.where(mask, grad, 0.)
    if STATIC:
        dz = tl.zeros(z.shape, tl.float32)
        da = tl.zeros(z.shape, tl.float32)
        dc = tl.zeros(z.shape, tl.float32)
        dd = tl.zeros(z.shape, tl.float32)
    else:
        du = grad * a
        if NORM:
            dx = rho * (du - unit * (tl.sum(du * unit, 0) / R))
        else:
            dx = du
        dx = tl.where(mask, dx, 0.)
        dz = dx * c
        da = grad * unit
        dc = dx * z
        dd = dx
    db = grad * 0. if CENTER_BIAS else grad
    return dz, da, db, dc, dd


@triton.jit
def _load_value_and_key(
    values, keys, source, token, d, r,
    D: tl.constexpr, R: tl.constexpr, KEY_OFFSET: tl.constexpr,
    KEY_STATIC: tl.constexpr, HAS_KEYS: tl.constexpr, REUSE_TAIL: tl.constexpr,
    BD: tl.constexpr,
    LIST: tl.constexpr, SS: tl.constexpr, RS: tl.constexpr, FS: tl.constexpr,
    UNIFORM: tl.constexpr, VALUE_DTYPE: tl.constexpr,
    DIRECT: tl.constexpr, ROW_STRIDES: tl.constexpr, FEATURE_STRIDES: tl.constexpr,
    K_LIST: tl.constexpr, K_SS: tl.constexpr, K_RS: tl.constexpr, K_FS: tl.constexpr,
    K_UNIFORM: tl.constexpr, K_VALUE_DTYPE: tl.constexpr,
    K_DIRECT: tl.constexpr, K_ROW_STRIDES: tl.constexpr, K_FEATURE_STRIDES: tl.constexpr,
):
    """Load each full-width value once and reuse its resident key when bounded."""
    vp, vs = _read_pointer(values, source, token, LIST, SS, RS, FS,
                           UNIFORM, VALUE_DTYPE, DIRECT, ROW_STRIDES, FEATURE_STRIDES)
    v = tl.load(vp + _feature_offset(d, vs), d < D, other=0).to(tl.float32)
    if KEY_STATIC:
        kz = tl.zeros(r.shape, tl.float32)
    elif HAS_KEYS:
        kp, ks = _read_pointer(keys, source, token, K_LIST, K_SS, K_RS, K_FS,
                               K_UNIFORM, K_VALUE_DTYPE, K_DIRECT,
                               K_ROW_STRIDES, K_FEATURE_STRIDES)
        kz = tl.load(kp + _feature_offset(r, ks), r < R, other=0).to(tl.float32)
    elif R == D:
        kz = v
    elif REUSE_TAIL:
        kz = tl.where(r < R, tl.gather(v, tl.minimum(KEY_OFFSET + r, BD - 1), 0), 0.)
    else:
        kz = tl.load(vp + _feature_offset(KEY_OFFSET + r, vs), r < R, other=0).to(tl.float32)
    return v, kz


@triton.jit
def _forward_kernel(
    values, keys, query_input, parameters, output, mixed, logits, stats,
    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    KEY_OFFSET: tl.constexpr, KEY_NORM: tl.constexpr, QUERY_NORM: tl.constexpr,
    KEY_STATIC: tl.constexpr, QUERY_STATIC: tl.constexpr, HAS_KEYS: tl.constexpr,
    KINDS: tl.constexpr, CONSTANTS: tl.constexpr, EPS: tl.constexpr,
    SCALE: tl.constexpr, SAVE_AUX: tl.constexpr, REUSE_TAIL: tl.constexpr,
    BD: tl.constexpr, BR: tl.constexpr,
    LIST: tl.constexpr, SS: tl.constexpr, RS: tl.constexpr, FS: tl.constexpr,
    UNIFORM: tl.constexpr, VALUE_DTYPE: tl.constexpr,
    DIRECT: tl.constexpr, ROW_STRIDES: tl.constexpr, FEATURE_STRIDES: tl.constexpr,
    K_LIST: tl.constexpr, K_SS: tl.constexpr, K_RS: tl.constexpr, K_FS: tl.constexpr,
    K_UNIFORM: tl.constexpr, K_VALUE_DTYPE: tl.constexpr,
    K_DIRECT: tl.constexpr, K_ROW_STRIDES: tl.constexpr, K_FEATURE_STRIDES: tl.constexpr,
    Q_RS: tl.constexpr, Q_FS: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD)
    r = tl.arange(0, BR)
    rm = r < R
    ka = _parameter(parameters, r, R, 0, KINDS, CONSTANTS)
    kb = _parameter(parameters, r, R, 1, KINDS, CONSTANTS)
    kc = _parameter(parameters, r, R, 2, KINDS, CONSTANTS)
    kd = _parameter(parameters, r, R, 3, KINDS, CONSTANTS)
    qa = _parameter(parameters, r, R, 4, KINDS, CONSTANTS)
    qb = _parameter(parameters, r, R, 5, KINDS, CONSTANTS)
    qc = _parameter(parameters, r, R, 6, KINDS, CONSTANTS)
    qd = _parameter(parameters, r, R, 7, KINDS, CONSTANTS)
    if QUERY_STATIC:
        qz = tl.zeros((BR,), tl.float32)
    else:
        qz = tl.load(query_input + n * Q_RS + _feature_offset(r, Q_FS), rm, other=0).to(tl.float32)
    q, _qu, _qrho = _transform(qz, qa, qb, qc, qd, rm, R,
                               QUERY_NORM, QUERY_STATIC, EPS)
    # Peel the first source: the online-softmax identity has no previous
    # mixture to rescale. Keep exp(score - score), rather than an unconditional
    # one, so nonfinite logits retain the original softmax's NaN propagation.
    v, kz = _load_value_and_key(
        values, keys, 0, n, d, r, D, R, KEY_OFFSET, KEY_STATIC, HAS_KEYS, REUSE_TAIL, BD,
        LIST, SS, RS, FS, UNIFORM, VALUE_DTYPE, DIRECT, ROW_STRIDES, FEATURE_STRIDES,
        K_LIST, K_SS, K_RS, K_FS, K_UNIFORM, K_VALUE_DTYPE, K_DIRECT,
        K_ROW_STRIDES, K_FEATURE_STRIDES)
    k, _ku, _krho = _transform(kz, ka, kb, kc, kd, rm, R,
                               KEY_NORM, KEY_STATIC, EPS, CENTER_BIAS=True)
    maximum = tl.sum(k * q, 0) * SCALE
    denom = tl.exp(maximum - maximum)
    acc = denom * v
    if SAVE_AUX:
        tl.store(logits + n, maximum)
    if KEY_STATIC and not SAVE_AUX:
        # One shared static key gives identical logits for every source. The
        # mixture is their mean; only the first score is needed to preserve
        # nonfinite-logit behavior. Training keeps the original softmax adjoint.
        for s in range(1, S):
            vp, vs = _read_pointer(values, s, n, LIST, SS, RS, FS, UNIFORM,
                                   VALUE_DTYPE, DIRECT, ROW_STRIDES, FEATURE_STRIDES)
            v = tl.load(vp + _feature_offset(d, vs), d < D, other=0).to(tl.float32)
            acc += v
        result = acc / S
    else:
        for s in range(1, S):
            v, kz = _load_value_and_key(
                values, keys, s, n, d, r, D, R, KEY_OFFSET, KEY_STATIC, HAS_KEYS, REUSE_TAIL, BD,
                LIST, SS, RS, FS, UNIFORM, VALUE_DTYPE, DIRECT, ROW_STRIDES, FEATURE_STRIDES,
                K_LIST, K_SS, K_RS, K_FS, K_UNIFORM, K_VALUE_DTYPE, K_DIRECT,
                K_ROW_STRIDES, K_FEATURE_STRIDES)
            k, _ku, _krho = _transform(kz, ka, kb, kc, kd, rm, R,
                                       KEY_NORM, KEY_STATIC, EPS, CENTER_BIAS=True)
            score = tl.sum(k * q, 0) * SCALE
            new_max = tl.maximum(maximum, score)
            rescale = tl.exp(maximum - new_max)
            weight = tl.exp(score - new_max)
            denom = denom * rescale + weight
            acc = acc * rescale + weight * v
            maximum = new_max
            if SAVE_AUX:
                tl.store(logits + s * N + n, score)
        result = acc / denom
    tl.store(output + n * D + d, result, d < D)
    if SAVE_AUX:
        tl.store(mixed + n * D + d, result, d < D)
        tl.store(stats + n, maximum)
        tl.store(stats + N + n, 1. / denom)


@triton.jit
def _store_partial(partials, gradient, n, r, R: tl.constexpr,
                   INDEX: tl.constexpr, KINDS: tl.constexpr,
                   OFFSETS: tl.constexpr, N: tl.constexpr,
                   PARTIAL_WIDTH: tl.constexpr, COEFFICIENT_MAJOR: tl.constexpr):
    # Each coefficient owns a contiguous slab: [N] for a scalar or [N, R]
    # for a vector.  A token-major [N, sum(widths)] layout would make every
    # scalar reduction read one FP32 value at a potentially very wide stride.
    # Grouping by coefficient keeps scalar loads coalesced while retaining
    # contiguous rank lanes for the vector writer and reducer.
    if KINDS[INDEX] == 1:
        if COEFFICIENT_MAJOR:
            offset = OFFSETS[INDEX] * N + n
        else:
            offset = n * PARTIAL_WIDTH + OFFSETS[INDEX]
        tl.store(partials + offset, tl.sum(gradient, 0))
    elif KINDS[INDEX] == 2:
        if COEFFICIENT_MAJOR:
            offset = OFFSETS[INDEX] * N + n * R + r
        else:
            offset = n * PARTIAL_WIDTH + OFFSETS[INDEX] + r
        tl.store(partials + offset, gradient, r < R)


@triton.jit
def _backward_kernel(
    values, keys, query_input, parameters, mixed, grad_output, logits, stats,
    grad_values, grad_keys, grad_query_input, partials,
    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    KEY_OFFSET: tl.constexpr, KEY_NORM: tl.constexpr, QUERY_NORM: tl.constexpr,
    KEY_STATIC: tl.constexpr, QUERY_STATIC: tl.constexpr, HAS_KEYS: tl.constexpr,
    KINDS: tl.constexpr, CONSTANTS: tl.constexpr, GRAD_KINDS: tl.constexpr,
    OFFSETS: tl.constexpr, PARTIAL_WIDTH: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    REUSE_TAIL: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
    LIST: tl.constexpr, SS: tl.constexpr, RS: tl.constexpr, FS: tl.constexpr,
    UNIFORM: tl.constexpr, VALUE_DTYPE: tl.constexpr,
    DIRECT: tl.constexpr, ROW_STRIDES: tl.constexpr, FEATURE_STRIDES: tl.constexpr,
    K_LIST: tl.constexpr, K_SS: tl.constexpr, K_RS: tl.constexpr, K_FS: tl.constexpr,
    K_UNIFORM: tl.constexpr, K_VALUE_DTYPE: tl.constexpr,
    K_DIRECT: tl.constexpr, K_ROW_STRIDES: tl.constexpr, K_FEATURE_STRIDES: tl.constexpr,
    Q_RS: tl.constexpr, Q_FS: tl.constexpr,
    G_RS: tl.constexpr, G_FS: tl.constexpr,
    COEFFICIENT_MAJOR: tl.constexpr = False,
):
    n = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD)
    r = tl.arange(0, BR)
    rm = r < R
    ka = _parameter(parameters, r, R, 0, KINDS, CONSTANTS)
    kb = _parameter(parameters, r, R, 1, KINDS, CONSTANTS)
    kc = _parameter(parameters, r, R, 2, KINDS, CONSTANTS)
    kd = _parameter(parameters, r, R, 3, KINDS, CONSTANTS)
    qa = _parameter(parameters, r, R, 4, KINDS, CONSTANTS)
    qb = _parameter(parameters, r, R, 5, KINDS, CONSTANTS)
    qc = _parameter(parameters, r, R, 6, KINDS, CONSTANTS)
    qd = _parameter(parameters, r, R, 7, KINDS, CONSTANTS)
    if QUERY_STATIC:
        qz = tl.zeros((BR,), tl.float32)
    else:
        qz = tl.load(query_input + n * Q_RS + _feature_offset(r, Q_FS), rm, other=0).to(tl.float32)
    q, qu, qrho = _transform(qz, qa, qb, qc, qd, rm, R,
                             QUERY_NORM, QUERY_STATIC, EPS)
    gout = tl.load(grad_output + n * G_RS + _feature_offset(d, G_FS),
                   d < D, other=0).to(tl.float32)
    out = tl.load(mixed + n * D + d, d < D, other=0).to(tl.float32)
    delta = tl.sum(out * gout, 0)
    maximum = tl.load(stats + n)
    inv_denom = tl.load(stats + N + n)
    dq = tl.zeros((BR,), tl.float32)
    dka = tl.zeros((BR,), tl.float32)
    dkb = tl.zeros((BR,), tl.float32)
    dkc = tl.zeros((BR,), tl.float32)
    dkd = tl.zeros((BR,), tl.float32)
    # The score adjoint sums to zero exactly. For a saturated softmax the
    # largest-probability source otherwise subtracts nearly equal D-wide
    # dot products, amplifying FP32 cancellation into routing gradients.
    # Visit that source last and derive its finite adjoint from the others.
    # This scans only S scalar logits and still loads every value once.
    # Strict > retains the first maximum deterministically when scores tie.
    anchor = tl.full((), 0, tl.int32)
    anchor_score = tl.load(logits + n)
    for source_index in range(1, S):
        source_score = tl.load(logits + source_index * N + n)
        anchor = tl.where(source_score > anchor_score, source_index, anchor)
        anchor_score = tl.maximum(anchor_score, source_score)
    score_grad_sum = tl.full((), 0., tl.float32)
    for order in range(S):
        s = tl.where(order == S - 1, anchor,
                     tl.where(order == anchor, S - 1, order))
        v, kz = _load_value_and_key(
            values, keys, s, n, d, r, D, R, KEY_OFFSET, KEY_STATIC, HAS_KEYS, REUSE_TAIL, BD,
            LIST, SS, RS, FS, UNIFORM, VALUE_DTYPE, DIRECT, ROW_STRIDES, FEATURE_STRIDES,
            K_LIST, K_SS, K_RS, K_FS, K_UNIFORM, K_VALUE_DTYPE, K_DIRECT,
            K_ROW_STRIDES, K_FEATURE_STRIDES)
        k, ku, krho = _transform(kz, ka, kb, kc, kd, rm, R,
                                  KEY_NORM, KEY_STATIC, EPS, CENTER_BIAS=True)
        p = tl.exp(tl.load(logits + s * N + n) - maximum) * inv_denom
        ds = p * (tl.sum(v * gout, 0) - delta) * SCALE
        # Keep a nonfinite original derivative visible; invalid inputs or
        # upstream gradients must not be converted into a finite zero.
        ds = tl.where((order == S - 1) & (tl.abs(ds) < float("inf")),
                      -score_grad_sum, ds)
        score_grad_sum += ds
        dq += ds * k
        dkz, da, db, dc, dd = _transform_backward(ds * q, kz, ku, krho,
                                                   ka, kc, rm, R, KEY_NORM, KEY_STATIC,
                                                   CENTER_BIAS=True)
        dka += da
        dkb += db
        dkc += dc
        dkd += dd
        gp = _write_pointer(grad_values, s, n, N, D, LIST, VALUE_DTYPE, DIRECT, S)
        if HAS_KEYS:
            gkp = _write_pointer(grad_keys, s, n, N, R, K_LIST, K_VALUE_DTYPE, K_DIRECT, S)
            tl.store(gkp + r, dkz, rm)
            tl.store(gp + d, p * gout, d < D)
        elif KEY_STATIC:
            tl.store(gp + d, p * gout, d < D)
        elif R == D:
            tl.store(gp + d, p * gout + dkz, d < D)
        else:
            # Disjoint masks: each value-gradient element crosses its storage
            # boundary once, after direct and routing derivatives have joined.
            tl.store(gp + d, p * gout, (d < D) & ((d < KEY_OFFSET) | (d >= KEY_OFFSET + R)))
            if REUSE_TAIL:
                gt = tl.where(rm, tl.gather(gout, tl.minimum(KEY_OFFSET + r, BD - 1), 0), 0.)
            else:
                gt = tl.load(grad_output + n * G_RS + _feature_offset(KEY_OFFSET + r, G_FS),
                             rm, other=0).to(tl.float32)
            tl.store(gp + KEY_OFFSET + r, p * gt + dkz, rm)
    dqz, dqa, dqb, dqc, dqd = _transform_backward(dq, qz, qu, qrho,
                                                  qa, qc, rm, R, QUERY_NORM, QUERY_STATIC)
    if not QUERY_STATIC:
        tl.store(grad_query_input + n * R + r, dqz, rm)
    _store_partial(partials, dka, n, r, R, 0, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)
    _store_partial(partials, dkb, n, r, R, 1, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)
    _store_partial(partials, dkc, n, r, R, 2, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)
    _store_partial(partials, dkd, n, r, R, 3, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)
    _store_partial(partials, dqa, n, r, R, 4, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)
    _store_partial(partials, dqb, n, r, R, 5, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)
    _store_partial(partials, dqc, n, r, R, 6, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)
    _store_partial(partials, dqd, n, r, R, 7, GRAD_KINDS, OFFSETS, N, PARTIAL_WIDTH, COEFFICIENT_MAJOR)


def _reduction_tiles(rank, grad_kinds):
    active = tuple(i for i, kind in enumerate(grad_kinds) if kind)
    starts = [0]
    for i in active:
        starts.append(starts[-1] + (triton.cdiv(rank, 32) if grad_kinds[i] == 2 else 1))
    return active, tuple(starts)


@triton.jit
def _parameter_reduce_kernel(partials, gradients, reduced, N: tl.constexpr,
                             R: tl.constexpr, KINDS: tl.constexpr,
                             OFFSETS: tl.constexpr, PARTIAL_WIDTH: tl.constexpr,
                             BN: tl.constexpr, BR: tl.constexpr,
                             CHUNK_ROWS: tl.constexpr, ACTIVE: tl.constexpr,
                             TILE_STARTS: tl.constexpr,
                             COEFFICIENT_MAJOR: tl.constexpr = False,
                             FLAT_REDUCTION_GRID: tl.constexpr = False):
    tile = tl.program_id(0)
    if CHUNK_ROWS > 0:
        if FLAT_REDUCTION_GRID:
            # CUDA grid.y is limited to 65535. Decode a flat launch for large
            # token reductions; promote before address arithmetic.
            linear = tl.program_id(0).to(tl.int64)
            chunk = linear // TILE_STARTS[-1]
            tile = linear % TILE_STARTS[-1]
        else:
            chunk = tl.program_id(1).to(tl.int64)
        begin = chunk * CHUNK_ROWS
        end = begin + CHUNK_ROWS
        reduced_rows: tl.constexpr = (N + CHUNK_ROWS - 1) // CHUNK_ROWS
    else:
        chunk = 0
        begin = 0
        end = N
    for ordinal in tl.static_range(len(ACTIVE)):
        if (tile >= TILE_STARTS[ordinal]) & (tile < TILE_STARTS[ordinal + 1]):
            # A scalar is one lane, not an R-wide masked vector tile.
            if KINDS[ACTIVE[ordinal]] == 1:
                acc = tl.full((), 0., tl.float32)
                for start in range(begin, end, BN):
                    n = (start + tl.arange(0, BN)).to(tl.int64)
                    if COEFFICIENT_MAJOR:
                        offset = OFFSETS[ACTIVE[ordinal]] * N + n
                    else:
                        offset = n * PARTIAL_WIDTH + OFFSETS[ACTIVE[ordinal]]
                    x = tl.load(partials + offset, n < N, other=0)
                    acc += tl.sum(x, 0)
                if CHUNK_ROWS > 0:
                    if COEFFICIENT_MAJOR:
                        offset = OFFSETS[ACTIVE[ordinal]] * reduced_rows + chunk
                    else:
                        offset = chunk * PARTIAL_WIDTH + OFFSETS[ACTIVE[ordinal]]
                    tl.store(reduced + offset, acc)
                else:
                    tl.store(gradients[ACTIVE[ordinal]], acc)
            else:
                r = (tile - TILE_STARTS[ordinal]) * BR + tl.arange(0, BR)
                acc = tl.zeros((BR,), tl.float32)
                for start in range(begin, end, BN):
                    n = (start + tl.arange(0, BN)).to(tl.int64)
                    if COEFFICIENT_MAJOR:
                        offset = OFFSETS[ACTIVE[ordinal]] * N + n[:, None] * R + r[None, :]
                    else:
                        offset = n[:, None] * PARTIAL_WIDTH + OFFSETS[ACTIVE[ordinal]] + r[None, :]
                    x = tl.load(partials + offset,
                                (n[:, None] < N) & (r[None, :] < R), other=0)
                    acc += tl.sum(x, 0)
                if CHUNK_ROWS > 0:
                    if COEFFICIENT_MAJOR:
                        offset = OFFSETS[ACTIVE[ordinal]] * reduced_rows + chunk * R + r
                    else:
                        offset = chunk * PARTIAL_WIDTH + OFFSETS[ACTIVE[ordinal]] + r
                    tl.store(reduced + offset, acc, r < R)
                else:
                    tl.store(gradients[ACTIVE[ordinal]] + r, acc, r < R)


def _forward_warps(rank, width, packed, kinds, base):
    # Reconstructed conservative bound, not the unavailable original fitted predicate.
    if packed and triton.next_power_of_2(width) >= 8192 and rank > 1024 and kinds.count(2) >= 4:
        return max(base, 8)
    return base


def _backward_warps(rank, width, packed, kinds, grad_kinds, base):
    padded_rank = triton.next_power_of_2(rank)
    wide_affine = padded_rank >= 2048 and kinds.count(2) >= 4 and 2 in kinds[:4]
    ragged_r64 = rank == 64 and width > 2048 and triton.next_power_of_2(width) != width
    # Scalars also have rank-wide derivative vectors until the final reduction.
    key_gradients = sum(kind != 0 for kind in grad_kinds[:4])
    tensor_reads = sum(kind != 0 for kind in kinds)
    wide_packed = (packed and triton.next_power_of_2(width) >= 8192
                   and padded_rank >= 1024 and key_gradients >= 3 and tensor_reads >= 6)
    wide_scalar = (padded_rank >= 2048 and key_gradients >= 3 and tensor_reads >= 6)
    # Keeping the query's affine adjoints live across a wide source loop can
    # spill on SM100 even with literal key coefficients (D=4096, R=1024).
    # Eight warps halve that case's registers per thread and remove the spill;
    # adjacent listed-source widths/ranks also compile without spilling.
    # This is a compiler resource guard, not a measured latency threshold.
    wide_list_query = (not packed and width >= 4096
                       and padded_rank >= 1024 and grad_kinds[4:].count(2) >= 2)
    return max(base, 8) if (wide_affine or ragged_r64 or wide_packed or wide_scalar
                           or wide_list_query) else base


def _geometry(sources, packed):
    first = sources[0]
    shape = tuple(first.shape[1:] if packed else first.shape)
    return shape, math.prod(shape[:-1]), first.shape[0] if packed else len(sources), shape[-1]


def _arguments(coefficients, indices, constants, source, rank):
    parameters, kinds, offsets = [], [], []
    width = 0
    for index in indices:
        offsets.append(width)
        if index < 0:
            parameters.append(source)
            kinds.append(0)
        else:
            value = coefficients[index]
            parameters.append(value.contiguous())
            kind = 1 if value.numel() == 1 else 2
            kinds.append(kind)
            width += 1 if kind == 1 else rank
    return tuple(parameters), tuple(kinds), tuple(offsets), width


def _query_layout(query_input, source):
    if query_input is None:
        return source, 0, 0
    row = _affine_row_stride(query_input)
    if row is None:
        query_input = query_input.contiguous()
        row = _affine_row_stride(query_input)
    return query_input, row, query_input.stride(-1)


def _common(sources, keys, query_input, coefficients, indices, constants, packed,
            keys_packed, rank, key_offset, key_norm, query_norm, eps, scale,
            gradients=None, key_gradients=None):
    shape, n, s, d = _geometry(sources, packed)
    value, grad_value, fields, value_keepalive = _prepare_routed_sources(sources, packed, gradients)
    if keys:
        key_value, grad_key, key_fields, key_keepalive = _prepare_routed_sources(keys, keys_packed, key_gradients)
    else:
        key_value, grad_key, key_fields, key_keepalive = value, grad_value, fields, ()
    q, qrow, qfeature = _query_layout(query_input, sources[0])
    parameters, kinds, offsets, partial_width = _arguments(coefficients, indices, constants, sources[0], rank)
    common = dict(N=n, S=s, D=d, R=rank, KEY_OFFSET=key_offset,
                  KEY_NORM=key_norm, QUERY_NORM=query_norm,
                  KEY_STATIC=(indices[0] < 0 and constants[0] == 0.),
                  QUERY_STATIC=(indices[4] < 0 and constants[4] == 0.),
                  HAS_KEYS=bool(keys), KINDS=kinds, CONSTANTS=tuple(constants),
                  EPS=eps, SCALE=scale,
                  REUSE_TAIL=(rank in (32, 64) and d % 32 == 0 and d <= 2048), **fields,
                  **{"K_" + name: item for name, item in key_fields.items()}, Q_RS=qrow, Q_FS=qfeature)
    # One warp keeps small-rank reductions local; wider ranks use four warps.
    # These are bounded candidates, not measured hardware dispatch thresholds.
    options = dict(num_warps=(8 if rank >= 2048 else
                             1 if rank < 128 and d <= 2048 else 4),
                   num_stages=1, enable_fp_fusion=False)
    return (shape, value, key_value, q, parameters, grad_value, grad_key,
            common, options, offsets, partial_width, (value_keepalive, key_keepalive))


def forward(sources, keys, query_input, coefficients, indices, constants, packed,
            keys_packed, rank, key_offset, key_norm, query_norm, eps, scale,
            save_aux=True, *, forward_mode="online"):
    (shape, value, key_value, q, parameters, _gv, _gk, common, options,
     _offsets, _pw, keepalive) = _common(
         sources, keys, query_input, coefficients, indices, constants, packed,
         keys_packed, rank, key_offset, key_norm, query_norm, eps, scale)
    first = sources[0]
    n, s, d = common["N"], common["S"], common["D"]
    options = dict(options, num_warps=_forward_warps(rank, d, packed, common["KINDS"], options["num_warps"]))
    output = first.new_empty(shape)
    if save_aux:
        mixed = first.new_empty((n, d), dtype=torch.float32)
        logits = first.new_empty((s, n), dtype=torch.float32)
        stats = first.new_empty((2, n), dtype=torch.float32)
    else:
        # Dummy pointers are never accessed in SAVE_AUX=False specialization.
        mixed = logits = stats = output
    kernel = _forward_kernel
    if forward_mode != "online":
        # Explicit private benchmark switch, not production dispatch.
        from .routed_candidates import _conditional_forward_kernel, _score_first_forward_kernel
        if forward_mode == "conditional":
            kernel = _conditional_forward_kernel
        elif forward_mode == "score_first":
            kernel = _score_first_forward_kernel
            options = dict(options, BS=triton.next_power_of_2(s))
        else:
            raise ValueError("forward_mode must be online, conditional, or score_first")
    kernel[(n,)](
        value, key_value, q, parameters, output, mixed, logits, stats,
        SAVE_AUX=save_aux, BD=triton.next_power_of_2(d), BR=triton.next_power_of_2(rank),
        **common, **options)
    del keepalive
    return (output, mixed, logits, stats) if save_aux else output


def backward(sources, keys, query_input, coefficients, indices, constants, packed,
             keys_packed, rank, key_offset, key_norm, query_norm, eps, scale,
             mixed, logits, stats, grad_output, coefficient_grad_mask=None, *,
             coefficient_major=False):
    gradients = [torch.empty_like(v, memory_format=torch.contiguous_format) for v in sources]
    key_gradients = [torch.empty_like(k, memory_format=torch.contiguous_format) for k in keys]
    (shape, value, key_value, q, parameters, grad_value, grad_key, common, options,
     offsets, pw, keepalive) = _common(
         sources, keys, query_input, coefficients, indices, constants, packed,
         keys_packed, rank, key_offset, key_norm, query_norm, eps, scale,
         gradients, key_gradients)
    first = sources[0]
    n, d = common["N"], common["D"]
    # Gradient activity is explicit call metadata, not a requires_grad probe
    # inside an opaque operator. AOT can detach its runtime inputs. Read kinds
    # remain independent: frozen tensor coefficients still affect the output.
    if coefficient_grad_mask is None:
        coefficient_grad_mask = [True] * len(coefficients)
    if len(coefficient_grad_mask) != len(coefficients):
        raise ValueError("coefficient_grad_mask must match the coefficient count")
    grad_kinds = tuple(kind if index >= 0 and coefficient_grad_mask[index] else 0
                       for kind, index in zip(common["KINDS"], indices))
    options = dict(options, num_warps=_backward_warps(
        rank, d, packed, common["KINDS"], grad_kinds, options["num_warps"]))
    offsets, pw = [], 0
    for kind in grad_kinds:
        offsets.append(pw)
        pw += 1 if kind == 1 else rank if kind == 2 else 0
    offsets = tuple(offsets)
    grad_query = (torch.empty_like(query_input, memory_format=torch.contiguous_format)
                  if query_input is not None else None)
    # A private explicit benchmark candidate; token-major remains the default
    # until native timings resolve its producer/consumer cache tradeoff.
    partials = first.new_empty((n * pw,), dtype=torch.float32) if pw else first
    # Affine row/feature strides include broadcast gradients from sum losses
    # and sliced views. Materialize only non-affine leading dimensions.
    grad_output, grad_row, grad_feature = _query_layout(grad_output, first)
    _backward_kernel[(n,)](
        value, key_value, q, parameters, mixed, grad_output, logits, stats,
        grad_value, grad_key if grad_key is not None else value,
        grad_query if grad_query is not None else value, partials,
        GRAD_KINDS=grad_kinds, OFFSETS=offsets, PARTIAL_WIDTH=pw,
        COEFFICIENT_MAJOR=coefficient_major, G_RS=grad_row, G_FS=grad_feature,
        BD=triton.next_power_of_2(d),
        BR=triton.next_power_of_2(rank), **common, **options)
    coefficient_gradients = [torch.empty_like(p, memory_format=torch.contiguous_format)
                             if needed else None
                             for p, needed in zip(coefficients, coefficient_grad_mask)]
    if pw:
        grad_args = tuple(coefficient_gradients[index] if kind else first
                          for index, kind in zip(indices, grad_kinds))
        reduce_rows = n
        active, tile_starts = _reduction_tiles(rank, grad_kinds)
        reduce_width = rank if 2 in grad_kinds else 1
        # Preserve the original split decision, but launch only productive tiles.
        active_tiles = len(active) * triton.cdiv(reduce_width, 32)
        tiles = tile_starts[-1]
        if n > 1024 and active_tiles < 128:
            # A handful of scalar/narrow parameter CTAs cannot use the device
            # bandwidth for large batches.  Split the token reduction, retain
            # FP32 partials, and cast each parameter only at the final store.
            reduce_rows = triton.cdiv(n, 256)
            reduced = first.new_empty((reduce_rows * pw,), dtype=torch.float32)
            flat_grid = reduce_rows > 65535
            grid = (tiles * reduce_rows,) if flat_grid else (tiles, reduce_rows)
            _parameter_reduce_kernel[grid](
                partials, grad_args, reduced, N=n, R=rank, KINDS=grad_kinds,
                OFFSETS=offsets, PARTIAL_WIDTH=pw, BN=128, BR=32, CHUNK_ROWS=256, ACTIVE=active, TILE_STARTS=tile_starts,
                COEFFICIENT_MAJOR=coefficient_major, FLAT_REDUCTION_GRID=flat_grid,
                num_warps=4, num_stages=1)
            partials = reduced
        _parameter_reduce_kernel[(tiles,)](
            partials, grad_args, first, N=reduce_rows, R=rank, KINDS=grad_kinds, OFFSETS=offsets,
            PARTIAL_WIDTH=pw, BN=min(128, triton.next_power_of_2(reduce_rows)), BR=32, CHUNK_ROWS=0, ACTIVE=active, TILE_STARTS=tile_starts,
            COEFFICIENT_MAJOR=coefficient_major,
            num_warps=4, num_stages=1)
    del keepalive
    return gradients, key_gradients, grad_query, [g for g in coefficient_gradients if g is not None]


def _is_static(transform):
    return isinstance(transform.a, Real) and not isinstance(transform.a, torch.Tensor) and transform.a == 0


def _apply_transform(z, transform, rank, eps, source, *, center_bias=False):
    """Heterogeneous fallback before the shared fused mixer, fully differentiable."""
    dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    def coefficient(value):
        return value.to(dtype) if isinstance(value, torch.Tensor) else value
    b = coefficient(transform.b)
    if center_bias:
        b = b * 0.
    if _is_static(transform):
        if not isinstance(b, torch.Tensor):
            b = source.new_tensor(b, dtype=dtype)
        return b.expand(*source.shape[:-1], rank)
    x = z.to(dtype) * coefficient(transform.c) + coefficient(transform.d)
    if transform.rms_norm:
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return b + coefficient(transform.a) * x


def _routed_attnres_impl(values, latest, *, rank, key, query, key_offset,
                   query_offset, eps, scale, key_inputs=None, query_input=None):
    """Validated public-API adapter; all projection work remains autograd visible."""
    from ..routing import RoutingTransform
    from .routed_ops import routed_with_aux, routed_inference

    packed = isinstance(values, torch.Tensor)
    original_dtype = values.dtype if packed else values[0].dtype
    # Heterogeneous source transforms use a differentiable FP32 staging path.
    # Sharing this cast between the key branch and the value mixer ensures
    # their derivatives join before the original BF16 storage boundary.
    heterogeneous = isinstance(key, (tuple, list))
    configurations = (*key, query) if heterogeneous else (key, query)
    # Offline compilation exposes a register cliff for wide fused affine
    # parameter gradients.  This conservative resource bound is not tuning:
    # stage those transformations as FP32 autograd-visible PyTorch operations.
    stage_affine = rank >= 2048 and any(
        isinstance(getattr(config, name), torch.Tensor)
        for config in configurations for name in ("a", "b", "c", "d")
        if not (_is_static(config) and name in ("c", "d")))
    stage_sources = (key_inputs is None and
                     ((heterogeneous and any(not _is_static(item) for item in key))
                      or (not heterogeneous and (key.projection is not None or stage_affine)
                          and not _is_static(key))))
    # A shared FP32 source is needed only when its two derivative branches
    # must meet.  In inference (or frozen values), keep full-width mixing in
    # BF16 and stage only routing features.  Projection arithmetic stays FP32.
    need_value_grad = torch.is_grad_enabled() and any(
        value.requires_grad for value in ((values,) if packed else values))
    if stage_sources and need_value_grad:
        values = values.float() if packed else [v.float() for v in values]
    sources = [values] if packed else list(values)
    source_rows = tuple(values.unbind(0)) if packed else tuple(values)
    shared_key = not isinstance(key, (tuple, list))
    transforms = (key,) * len(source_rows) if shared_key else tuple(key)
    prepared_keys = []
    keys_packed = False
    if key_inputs is not None and not (shared_key and _is_static(key)):
        prepared_keys = [key_inputs] if isinstance(key_inputs, torch.Tensor) else list(key_inputs)
        keys_packed = isinstance(key_inputs, torch.Tensor)
    elif shared_key and key.projection is not None and not _is_static(key):
        # FP32 inputs preserve the precise projected equation; PyTorch uses its
        # GEMM backend and owns the projection weight gradients.
        prepared_keys = [torch.nn.functional.linear(v.float(), key.projection.float()) for v in sources]
        keys_packed = packed
    if not shared_key:
        raw_keys = (tuple(key_inputs.unbind(0)) if isinstance(key_inputs, torch.Tensor)
                    else tuple(key_inputs) if key_inputs is not None else (None,) * len(source_rows))
        prepared_keys = []
        for value, config, raw in zip(source_rows, transforms, raw_keys):
            if raw is None and not _is_static(config):
                raw = (torch.nn.functional.linear(value.float(), config.projection.float())
                       if config.projection is not None else value.narrow(-1, key_offset, rank))
            prepared_keys.append(_apply_transform(raw, config, rank, eps, value))
        keys_packed = False
        key = RoutingTransform(rms_norm=False)
    if _is_static(query):
        prepared_query = None
    elif query_input is not None:
        prepared_query = query_input
    elif query.projection is not None:
        prepared_query = torch.nn.functional.linear(latest.float(), query.projection.float())
    else:
        prepared_query = latest.narrow(-1, query_offset, rank)
    if stage_affine:
        if shared_key:
            raw_keys = (tuple(prepared_keys[0].unbind(0)) if keys_packed
                        else tuple(prepared_keys) if prepared_keys else
                        (None,) * len(source_rows))
            transformed = []
            for value, raw in zip(source_rows, raw_keys):
                if raw is None and not _is_static(key):
                    raw = value.narrow(-1, key_offset, rank)
                transformed.append(_apply_transform(raw, key, rank, eps, value, center_bias=True))
            prepared_keys = transformed
            keys_packed = False
            key = RoutingTransform(rms_norm=False)
        prepared_query = _apply_transform(prepared_query, query, rank, eps, source_rows[0])
        query = RoutingTransform(rms_norm=False)
    coefficients, indices, constants = [], [], []
    for config in (key, query):
        for name in ("a", "b", "c", "d"):
            item = getattr(config, name)
            if _is_static(config) and name in ("c", "d"):
                item = 1. if name == "c" else 0.
            if isinstance(item, torch.Tensor):
                indices.append(len(coefficients))
                coefficients.append(item)
                constants.append(0.)
            else:
                indices.append(-1)
                constants.append(float(item))
    args = (sources, prepared_keys, prepared_query, coefficients, indices, constants,
            packed, keys_packed, rank, key_offset, key.rms_norm, query.rms_norm, eps, scale)
    differentiable = (*sources, *prepared_keys, *coefficients)
    if prepared_query is not None:
        differentiable = (*differentiable, prepared_query)
    if torch.is_grad_enabled() and any(t.requires_grad for t in differentiable):
        coefficient_grad_mask = [p.requires_grad for p in coefficients]
        return routed_with_aux(*args, coefficient_grad_mask)[0].to(original_dtype)
    return routed_inference(*args).to(original_dtype)


def routed_attnres(values, latest, *, rank, key, query, key_offset,
                   query_offset, eps, scale, key_inputs=None, query_input=None):
    first = values if isinstance(values, torch.Tensor) else values[0]
    # .float() alone does not protect GEMM from ambient autocast.  The new
    # projection contract explicitly accumulates and stores routing inputs in
    # FP32, independently of the caller's mixed-precision context.
    with torch.autocast(device_type=first.device.type, enabled=False):
        return _routed_attnres_impl(
            values, latest, rank=rank, key=key, query=query,
            key_offset=key_offset, query_offset=query_offset, eps=eps, scale=scale,
            key_inputs=key_inputs, query_input=query_input)


__all__ = ["routed_attnres", "forward", "backward"]
