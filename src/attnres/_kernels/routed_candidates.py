"""Experimental alternative forward schedules; never selected automatically.
Native CUDA and interpreter qualification are required for this reconstruction.
"""
import triton
import triton.language as tl
from .routed import _parameter, _transform, _read_pointer, _load_value_and_key, _feature_offset

@triton.jit
def _conditional_forward_kernel(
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
                               KEY_NORM, KEY_STATIC, EPS, True)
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
                                       KEY_NORM, KEY_STATIC, EPS, True)
            score = tl.sum(k * q, 0) * SCALE
            new_max = tl.maximum(maximum, score)
            weight = tl.exp(score - new_max)
            if (maximum == new_max) & (maximum > -float("inf")) & (maximum < float("inf")):
                denom += weight
                acc += weight * v
            else:
                rescale = tl.exp(maximum - new_max)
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
def _score_first_forward_kernel(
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
    Q_RS: tl.constexpr, Q_FS: tl.constexpr, BS: tl.constexpr,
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
    lanes = tl.arange(0, BS)
    score_bank = tl.zeros(lanes.shape, tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0., tl.float32)
    for s in range(S):
        if KEY_STATIC:
            kz = tl.zeros((BR,), tl.float32)
        elif HAS_KEYS:
            kp, ks = _read_pointer(keys, s, n, K_LIST, K_SS, K_RS, K_FS,
                                   K_UNIFORM, K_VALUE_DTYPE, K_DIRECT,
                                   K_ROW_STRIDES, K_FEATURE_STRIDES)
            kz = tl.load(kp + _feature_offset(r, ks), rm, other=0).to(tl.float32)
        else:
            vp, vs = _read_pointer(values, s, n, LIST, SS, RS, FS, UNIFORM,
                                   VALUE_DTYPE, DIRECT, ROW_STRIDES, FEATURE_STRIDES)
            kz = tl.load(vp + _feature_offset(KEY_OFFSET + r, vs), rm, other=0).to(tl.float32)
        k, _ku, _krho = _transform(kz, ka, kb, kc, kd, rm, R,
                                    KEY_NORM, KEY_STATIC, EPS, True)
        score = tl.sum(k * q, 0) * SCALE
        score_bank = tl.where(lanes == s, score, score_bank)
        new_max = tl.maximum(maximum, score)
        denom = denom * tl.exp(maximum - new_max) + tl.exp(score - new_max)
        maximum = new_max
        if SAVE_AUX:
            tl.store(logits + s * N + n, score)
    acc = tl.zeros((BD,), tl.float32)
    for s in range(S):
        # Exactly one lane contributes. A masked sum avoids an extra HBM read.
        score = tl.sum(tl.where(lanes == s, score_bank, 0.), 0)
        vp, vs = _read_pointer(values, s, n, LIST, SS, RS, FS, UNIFORM,
                               VALUE_DTYPE, DIRECT, ROW_STRIDES, FEATURE_STRIDES)
        v = tl.load(vp + _feature_offset(d, vs), d < D, other=0).to(tl.float32)
        acc += tl.exp(score - maximum) * v
    result = acc / denom
    tl.store(output + n * D + d, result, d < D)
    if SAVE_AUX:
        tl.store(mixed + n * D + d, result, d < D)
        tl.store(stats + n, maximum)
        tl.store(stats + N + n, 1. / denom)

