"""Direct block reads over packed history or a source tuple and the current block sum."""
import torch
import triton
import triton.language as tl

from .._sources import _MAX_BLOCK_HISTORY, supports_source_block

# Fixed-arity launch slots. Longer blocks reduce consecutive chunks.
_GROUP_READS = 8


@triton.jit
def _values(H, P, s, n, cols, N: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
            HAS_PARTIAL: tl.constexpr, SOURCE_LIST: tl.constexpr):
    if SOURCE_LIST:
        base = H[0] + tl.full(s.shape, 0, tl.int64)
        for j in tl.static_range(1, S):
            base = tl.where(s == j, H[j], base)
        ptr = base[:, None] + n * D + cols[None, :]
    else:
        ptr = H + (s[:, None] * N + n) * D + cols[None, :]
    if HAS_PARTIAL:
        ptr = tl.where(s[:, None] == S, P + n * D + cols[None, :], ptr)
    return ptr


@triton.jit
def _key_affine(raw, A, B, r, R: tl.constexpr, GAIN_STRIDE: tl.constexpr):
    gain = 1. if A is None else tl.load(A + r*GAIN_STRIDE, r < R, 0.)
    x = raw * gain
    if B is not None:
        x += tl.load(B + r, r < R, 0.)
    return x, gain


@triton.jit
def _store_grad(DH, DP, GH, GP, s, n, cols, grad, mask, N: tl.constexpr, D: tl.constexpr,
                S: tl.constexpr, HAS_PARTIAL: tl.constexpr, ACCUMULATE: tl.constexpr,
                SOURCE_LIST: tl.constexpr):
    if SOURCE_LIST:
        # Each output is a distinct mutation, including when two source inputs alias.
        for j in tl.static_range(S):
            value = tl.sum(tl.where(s[:, None] == j, grad, 0.), 0)
            tl.store(DH[j] + n * D + cols, value, mask)
    else:
        offset = (s[:, None] * N + n) * D + cols[None, :]
        valid = (s[:, None] < S) & mask[None, :]
        combined = grad
        if ACCUMULATE:
            combined += tl.load(GH + offset, valid, 0).to(tl.float32)
        tl.store(DH + offset, combined, valid)
    if HAS_PARTIAL:
        local = tl.sum(tl.where(s[:, None] == S, grad, 0.), 0)
        if GP is not None:
            local += tl.load(GP + n * D + cols, mask, 0).to(tl.float32)
        tl.store(DP + n * D + cols, local, mask)


@triton.jit
def _forward(H, P, L, Pout, Q, A, B, Y, W, I, C, N: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
             R: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
             HAS_PARTIAL: tl.constexpr, GAIN_STRIDE: tl.constexpr, EPS: tl.constexpr,
             SCALE: tl.constexpr, SOURCE_LIST: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    s, d, r = tl.arange(0, BS), tl.arange(0, BD), tl.arange(0, BR)
    valid = s < S + HAS_PARTIAL
    raw = tl.load(_values(H, P, s, n, D-R+r, N, D, S, HAS_PARTIAL, SOURCE_LIST),
                  valid[:, None] & (r[None, :] < R), 0).to(tl.float32)
    if L is not None:
        old = tl.load(P + n*D + D-R+r, r < R, 0).to(tl.float32)
        last = tl.load(L + n*D + D-R+r, r < R, 0).to(tl.float32)
        raw = tl.where(s[:, None] == S, (old+last).to(tl.bfloat16)[None, :], raw)
    # A common unnormalized key bias contributes the same offset to every logit.
    x, _ = _key_affine(raw, A, B if I is not None else None, r, R, GAIN_STRIDE)
    q = tl.load(Q + n*R + r, r < R, 0)
    if I is None:
        if B is not None:
            # Finite shared biases cancel across scores. Preserve nonfinite propagation.
            bias = tl.load(B + r, r < R, 0.)
            x += tl.where(tl.abs(bias) < float("inf"), 0., float("nan"))[None, :]
        logits = tl.sum(x*q[None, :], 1)*SCALE
    else:
        inv = tl.rsqrt(tl.sum(x*x, 1) / R + EPS)
        tl.store(I + n*(S+HAS_PARTIAL) + s, inv, valid)
        if C is not None:
            projection = tl.sum(x*q[None, :], 1)*inv
            tl.store(C + n*(S+HAS_PARTIAL) + s, projection/R, valid)
            logits = projection*SCALE
        else:
            logits = tl.sum((x*inv[:, None])*q[None, :], 1)*SCALE
    logits = tl.where(valid, logits, -float("inf"))
    w = tl.exp(logits - tl.max(logits, 0))
    w = w / tl.sum(w, 0)
    v = tl.load(_values(H, P, s, n, d, N, D, S, HAS_PARTIAL, SOURCE_LIST),
                valid[:, None] & (d[None, :] < D), 0).to(tl.float32)
    if L is not None:
        old = tl.load(P + n*D + d, d < D, 0).to(tl.float32)
        last = tl.load(L + n*D + d, d < D, 0).to(tl.float32)
        updated = (old+last).to(tl.bfloat16)
        tl.store(Pout + n*D + d, updated, d < D)
        v = tl.where(s[:, None] == S, updated[None, :], v)
    tl.store(Y + n*D + d, tl.sum(w[:, None]*v, 0), d < D)
    offset = n*(S+HAS_PARTIAL) + s
    tl.store(W + offset, w, valid)


@triton.jit
def _store_parameter_grad(ptr, value, valid, SHARED: tl.constexpr):
    if SHARED:
        tl.atomic_add(ptr, value, valid, sem="relaxed")
    else:
        tl.store(ptr, value, valid)


@triton.jit
def _scalar_key_grad(raw, q, gain, B, ds, inv, r, R: tl.constexpr, EPS: tl.constexpr):
    # Dotting dL/dx with the raw key cancels the leading terms when x = a*s.
    # Differentiate the scalar directly so its epsilon-sized gradient survives.
    q_raw = tl.sum(raw*q[None, :], 1)
    numerator = EPS*q_raw
    if B is not None:
        bias = tl.load(B+r, r < R, 0.)
        x = raw*gain[None, :] + bias[None, :]
        numerator += (tl.sum(x*bias[None, :], 1)*q_raw
                      - tl.sum(x*raw, 1)*tl.sum(bias*q, 0))/R
    return tl.sum(ds*inv*inv*inv*numerator, 0)


@triton.jit
def _backward(H, P, Q, A, B, W, I, C, G, GH, GP, DH, DP, DQ, DA, DB, CO, N: tl.constexpr,
              S: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BS: tl.constexpr,
              BD: tl.constexpr, BR: tl.constexpr, HAS_PARTIAL: tl.constexpr,
              GAIN_STRIDE: tl.constexpr, SCALE: tl.constexpr, ACCUMULATE: tl.constexpr,
              PARAM_ROWS: tl.constexpr, SCALAR_GAIN: tl.constexpr, EPS: tl.constexpr,
              SOURCE_LIST: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    s, d, r = tl.arange(0, BS), tl.arange(0, BD), tl.arange(0, BR)
    valid = s < S + HAS_PARTIAL
    v = tl.load(_values(H, P, s, n, d, N, D, S, HAS_PARTIAL, SOURCE_LIST),
                valid[:, None] & (d[None, :] < D), 0).to(tl.float32)
    g = tl.load(G + n*D + d, d < D, 0).to(tl.float32)
    offset = n*(S+HAS_PARTIAL) + s
    w = tl.load(W + offset, valid, 0)

    # Center on the winning source so saturated softmaxes retain the smaller adjoints.
    dots = tl.sum(v*g[None, :], 1)
    anchor = tl.argmax(w, 0)
    diff = dots - tl.sum(tl.where(s == anchor, dots, 0.), 0)
    ds = w*(diff - tl.sum(w*diff, 0))*SCALE
    ds = tl.where((s == anchor) & (tl.abs(ds) < float("inf")),
                  -tl.sum(tl.where(s == anchor, 0., ds), 0), ds)

    q = tl.load(Q + n*R + r, r < R, 0)
    raw = tl.load(_values(H, P, s, n, D-R+r, N, D, S, HAS_PARTIAL, SOURCE_LIST),
                  valid[:, None] & (r[None, :] < R), 0).to(tl.float32)
    key, gain = _key_affine(raw, A, B if I is not None else None, r, R, GAIN_STRIDE)
    if I is None:
        sigma = ds
        dx = ds[:, None]*q[None, :]
    else:
        inv = tl.load(I + offset, valid, 0)
        key *= inv[:, None]
        sigma = inv*ds
        if C is not None:
            # The RMSNorm derivative reuses the query-key dot product from forward.
            projection = tl.load(C + offset, valid, 0)
        else:
            projection = tl.sum(key*q[None, :], 1)/R
        dx = sigma[:, None]*(q[None, :] - key*projection[:, None])
    tail = tl.load(G + n*D + D-R+r, r < R, 0).to(tl.float32)
    if CO is None:
        _store_grad(DH, DP, GH, GP, s, n, d, w[:, None]*g[None, :], d < D-R,
                    N, D, S, HAS_PARTIAL, ACCUMULATE, SOURCE_LIST)
        _store_grad(DH, DP, GH, GP, s, n, D-R+r, w[:, None]*tail[None, :] + dx*gain,
                    r < R, N, D, S, HAS_PARTIAL, ACCUMULATE, SOURCE_LIST)
    else:
        # These three scalars per token and source suffice to accumulate the shared history VJP.
        coeff = CO + n*3*S + s
        tl.store(coeff, w, s < S)
        tl.store(coeff + S, sigma, s < S)
        if I is not None:
            tl.store(coeff + 2*S, sigma*projection, s < S)
        if HAS_PARTIAL:
            wp = tl.sum(tl.where(s == S, w, 0.), 0)
            dp = wp*g
            dpt = wp*tail + tl.sum(tl.where(s[:, None] == S, dx, 0.), 0)*gain
            if GP is not None:
                dp += tl.load(GP + n*D + d, d < D-R, 0).to(tl.float32)
                dpt += tl.load(GP + n*D + D-R+r, r < R, 0).to(tl.float32)
            tl.store(DP + n*D + d, dp, d < D-R)
            tl.store(DP + n*D + D-R+r, dpt, r < R)
    tl.store(DQ + n*R+r, tl.sum(ds[:, None]*key, 0), r < R)
    row = n if PARAM_ROWS == N else n % PARAM_ROWS
    if DA is not None:
        if SCALAR_GAIN:
            if I is None:
                grad = tl.sum(tl.sum(dx*raw, 0), 0)
            else:
                grad = _scalar_key_grad(raw, q, gain, B, ds, inv, r, R, EPS)
            _store_parameter_grad(DA+row, grad, None, PARAM_ROWS != N)
        else:
            _store_parameter_grad(DA+row*R+r, tl.sum(dx*raw, 0), r < R, PARAM_ROWS != N)
    if DB is not None:
        _store_parameter_grad(DB+row*R+r, tl.sum(dx, 0), r < R, PARAM_ROWS != N)


@triton.jit
def _reduce_history(H, Q, A, B, grads, coeffs, GH, DH,
                    N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                    BD: tl.constexpr, BR: tl.constexpr, GAIN_STRIDE: tl.constexpr, EPS: tl.constexpr,
                    RMS_NORM: tl.constexpr, SOURCE_LIST: tl.constexpr, READS: tl.constexpr):
    index = tl.program_id(0).to(tl.int64)
    s, n = index % S, index // S
    d, r = tl.arange(0, BD), tl.arange(0, BR)
    off = (s*N + n)*D
    if SOURCE_LIST:
        base = H[0]
        for j in tl.static_range(1, S):
            base = tl.where(s == j, H[j], base)
        base += n*D
    else:
        base = H + off
    raw = tl.load(base + D-R+r, r < R, 0).to(tl.float32)
    key, gain = _key_affine(raw, A, B, r, R, GAIN_STRIDE)
    if RMS_NORM:
        key *= tl.rsqrt(tl.sum(key*key, 0)/R + EPS)
    value_grad = tl.full((BD,), 0., tl.float32)
    tail_grad = tl.full((BR,), 0., tl.float32)
    query_sum = tl.full((BR,), 0., tl.float32)
    correction = 0.
    for j in tl.static_range(READS):
        if grads[j] is not None:
            c = coeffs[j] + n*3*S + s
            w = tl.load(c)
            value_grad += w * tl.load(grads[j] + n*D+d, d < D-R, 0).to(tl.float32)
            tail_grad += w * tl.load(grads[j] + n*D+D-R+r, r < R, 0).to(tl.float32)
            query_sum += tl.load(c + S) * tl.load(Q + (j*N+n)*R+r, r < R, 0)
            if RMS_NORM:
                correction += tl.load(c + 2*S)
    if GH is not None:
        value_grad += tl.load(GH + off+d, d < D-R, 0).to(tl.float32)
        tail_grad += tl.load(GH + off+D-R+r, r < R, 0).to(tl.float32)
    if RMS_NORM:
        query_sum -= key*correction
    tail_grad += gain*query_sum
    if SOURCE_LIST:
        for j in tl.static_range(S):
            if s == j:
                tl.store(DH[j] + n*D+d, value_grad, d < D-R)
                tl.store(DH[j] + n*D+D-R+r, tail_grad, r < R)
    else:
        tl.store(DH + off+d, value_grad, d < D-R)
        tl.store(DH + off+D-R+r, tail_grad, r < R)


@triton.jit
def _history_backward(H, Q, A, B, G0, G1, G2, G3, C0, C1, C2, C3, GH, DH,
                      N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                      BD: tl.constexpr, BR: tl.constexpr, GAIN_STRIDE: tl.constexpr, EPS: tl.constexpr,
                      RMS_NORM: tl.constexpr, SOURCE_LIST: tl.constexpr):
    _reduce_history(H, Q, A, B, (G0, G1, G2, G3), (C0, C1, C2, C3), GH, DH, N, S, D, R,
                    BD, BR, GAIN_STRIDE, EPS, RMS_NORM, SOURCE_LIST, 4)


class HistoryGradient(torch.autograd.Function):
    """Carry four value adjoints and their score coefficients to a single history reduction."""

    @staticmethod
    def forward(ctx, history, queries, gain, bias, eps, rms_norm):
        s, n, d = history.shape
        ctx.save_for_backward(history, queries, gain, bias)
        ctx.eps, ctx.rms_norm = eps, rms_norm
        ctx.set_materialize_grads(False)
        # The read only uses each edge in backward. Each expanded tensor owns one storage element.
        return (history.view_as(history),
                *(history.new_empty(1).expand(n, d) for _ in range(4)),
                *(queries.new_empty(1).expand(n, 3, s) for _ in range(4)))

    @staticmethod
    def backward(ctx, grad_history, *read_grads):
        if all(g is None for g in read_grads[:4]):
            return grad_history, None, None, None, None, None
        history, queries, gain, bias = ctx.saved_tensors
        s, n, d = history.shape
        r = queries.shape[-1]
        dh = torch.empty_like(history)
        _history_backward[(s * n,)](history, queries, gain, bias,
                                  *(g.contiguous() if g is not None else None for g in read_grads),
                                  grad_history.contiguous() if grad_history is not None else None,
                                  dh, n, s, d, r, triton.next_power_of_2(d), triton.next_power_of_2(r),
                                  gain.stride(-1) if gain is not None and gain.size(-1) > 1 else 0, ctx.eps, ctx.rms_norm, False, num_warps=2)
        return dh, None, None, None, None, None


def _chain_history(history):
    # Histories larger than this benefit from a streaming gradient reduction.
    return history.numel() * history.element_size() <= 32 * 1024**2


def _parameter_buffer(query, rows, columns, needed):
    if not needed:
        return None
    if rows == query.size(0):
        return query.new_empty((rows, columns))
    return query.new_zeros((rows, columns))


def _parameter_views(gain, bias, n, r, rms_norm):
    # Keep FP32 scratch proportional to the token tile count. Limit each shard
    # to 64 token contributions and keep per-token writes for deterministic mode.
    rows = n
    if not torch.are_deterministic_algorithms_enabled():
        rows = min(n, max(32, triton.cdiv(n, 64)))
    if gain is not None:
        gain = gain.float().reshape(1, -1).expand(rows, -1)
    if bias is not None:
        bias = bias.float().expand(rows if rms_norm else 1, r)
    return gain, bias


def _block_read_warps(source_tile, value_tile):
    return max(1, source_tile * value_tile // 8192)


class BlockRead(torch.autograd.Function):
    """Return the mix, the optional history-gradient link and the optional new block sum."""

    @staticmethod
    def forward(ctx, history, partial, last, query, gain, bias, eps, scale, value_edge=None, score_edge=None, rms_norm=True):
        s, n, d = history.shape
        r = query.shape[-1]
        count = s + (partial is not None)
        dims = (n, s, d, r, triton.next_power_of_2(count), triton.next_power_of_2(d),
                triton.next_power_of_2(r), partial is not None, gain.stride(-1) if gain is not None and gain.size(-1) > 1 else 0)
        weights = query.new_empty((n, count))
        inverse = torch.empty_like(weights) if rms_norm else None
        projection = torch.empty_like(weights) if rms_norm and r >= 128 else None
        result = history.new_empty((n, d))
        updated = torch.empty_like(partial) if last is not None else None
        ctx.grouped = value_edge is not None
        ctx.num_warps = _block_read_warps(dims[4], dims[5])
        _forward[(n,)](history, partial, last, updated, query, gain, bias, result, weights, inverse, projection,
                       *dims, eps, scale, False, num_warps=ctx.num_warps)
        ctx.save_for_backward(history, updated if last is not None else partial, query, gain, bias,
                              weights, inverse, projection)
        ctx.added = last is not None
        ctx.dims, ctx.scale, ctx.eps = dims, scale, eps
        ctx.set_materialize_grads(False)
        # AOTAutograd can materialize a large zero adjoint even for an unused alias.
        carry = history.view_as(history) if not ctx.grouped and _chain_history(history) else None
        return result, carry, updated

    @staticmethod
    def backward(ctx, grad_mix, grad_history, grad_partial):
        if grad_mix is None:
            return grad_history, grad_partial, grad_partial if ctx.added else None, None, None, None, None, None, None, None, None
        history, partial, query, gain, bias, weights, inverse, projection = ctx.saved_tensors
        s, n = history.shape[:2]
        coeffs = query.new_empty((n, 3, s)) if ctx.grouped else None
        dh = None if ctx.grouped else torch.empty_like(history)
        dp = torch.empty_like(partial) if partial is not None else None
        dq = torch.empty_like(query)
        parameter = gain if gain is not None else bias
        rows = n if parameter is None else parameter.size(0)
        # Sharded gradients accumulate in FP32 and are reduced once across tokens and reads.

        scalar_gain = gain is not None and gain.size(-1) == 1
        da = _parameter_buffer(query, rows, 1 if scalar_gain else query.size(-1), ctx.needs_input_grad[4])
        db = _parameter_buffer(query, rows, query.size(-1), ctx.needs_input_grad[5] and inverse is not None)
        carry = grad_history.contiguous() if grad_history is not None else None
        grad_mix = grad_mix.contiguous()
        _backward[(n,)](history, partial, query, gain, bias, weights, inverse, projection,
                                     grad_mix, carry,
                                     grad_partial.contiguous() if grad_partial is not None else None,
                                     dh, dp, dq, da, db, coeffs,
                                     *ctx.dims, ctx.scale, carry is not None, rows, scalar_gain, ctx.eps, False,
                                     num_warps=ctx.num_warps)
        if inverse is None and ctx.needs_input_grad[5]:
            db = torch.zeros_like(bias)
        return dh, dp, dp if ctx.added else None, dq, da, db, None, None, grad_mix if ctx.grouped else None, coeffs, None


def train_block(history, queries, gain, bias, layers, eps, scale, *, rms_norm=True, query_at=None):
    """Visit sublayers in causal order, carrying one block sum and the last raw write."""
    s, d, r = history.shape[0], history.shape[-1], queries.shape[-1]
    reads = len(layers)
    if reads == 0 or history.numel() == 0 or not supports_source_block(d, r, s):
        raise ValueError("training block is empty or exceeds the native tile capacity")

    # The packed reducer takes four reads and joins the carry before the BF16
    # store. A single source has a direct first read on the attached history.
    grouped = query_at is None and reads == 4 and s > 1
    if query_at is None and reads > 1 and not grouped:
        completed, last = train_source_block(
            history.unbind(0), queries, gain, bias, layers, eps, scale, rms_norm=rms_norm,
        )
        return torch.cat((history, completed[-1].unsqueeze(0))), last

    flat = history.view(s, -1, d)
    n = flat.shape[1]
    chain_history = not grouped and _chain_history(history)
    gain, bias = _parameter_views(gain, bias, n, r, rms_norm)
    queries = queries.expand(len(layers), n, r)
    edges = None
    if grouped:
        queries = queries.contiguous()
        history_link, *edges = HistoryGradient.apply(flat, queries, gain, bias, eps, rms_norm)
        flat = flat.detach()
    partial = last = None
    for site, (layer, query) in enumerate(zip(layers, queries.unbind())):
        write = None
        if site == 1:
            partial = last
        elif site > 1:
            # A normal BF16 sublayer write can be summed while loading it for the read.
            if (query_at is None and (chain_history or grouped) and r >= 128
                    and last.shape == history.shape[1:]
                    and last.dtype == history.dtype and last.device == history.device):
                write = last.reshape(n, d).contiguous()
            else:
                partial = partial + last
        if query_at is not None and site > 0:
            query = query_at(site, last, partial).reshape(n, r)
        if s == 1 and site == 0:
            mixed = flat[0]
        else:
            if partial is not None and (partial.shape != history.shape[1:]
                    or partial.dtype != history.dtype or partial.device != history.device):
                raise ValueError("the partial sum must match the shape, dtype and device of a history value")
            p = None if partial is None else partial.reshape(n, d).contiguous()
            value_edge, score_edge = (edges[site], edges[4+site]) if grouped else (None, None)
            mixed, carry, updated = BlockRead.apply(flat, p, write, query.contiguous(), gain, bias, eps, scale,
                                                   value_edge, score_edge, rms_norm)
            if chain_history:
                flat = carry
            if write is not None:
                partial = updated.view(history.shape[1:])
        last = layer(mixed.view(history.shape[1:]))
    total = last if partial is None else partial + last
    packed = history_link if grouped else flat
    return torch.cat((packed.view_as(history), total.unsqueeze(0))), last


# Keep tensor arguments flat at the Dynamo/Triton boundary. Inside Triton the
# exact source count specializes the tuple indexing and removes unused slots.
@triton.jit
def _source_forward(H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15,
                    P, L, Pout, Q, A, B, Y, W, I, C, N: tl.constexpr, S: tl.constexpr,
                    D: tl.constexpr, R: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr,
                    BR: tl.constexpr, HAS_PARTIAL: tl.constexpr, GAIN_STRIDE: tl.constexpr,
                    EPS: tl.constexpr, SCALE: tl.constexpr):
    history = (H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15)
    _forward(history, P, L, Pout, Q, A, B, Y, W, I, C, N, S, D, R, BS, BD, BR,
             HAS_PARTIAL, GAIN_STRIDE, EPS, SCALE, True)


@triton.jit
def _source_backward(H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15,
                     O0, O1, O2, O3, O4, O5, O6, O7, O8, O9, O10, O11, O12, O13, O14, O15,
                     P, Q, A, B, W, I, C, G, GP, DP, DQ, DA, DB, CO, N: tl.constexpr,
                     S: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BS: tl.constexpr,
                     BD: tl.constexpr, BR: tl.constexpr, HAS_PARTIAL: tl.constexpr,
                     GAIN_STRIDE: tl.constexpr, SCALE: tl.constexpr, PARAM_ROWS: tl.constexpr,
                     SCALAR_GAIN: tl.constexpr, EPS: tl.constexpr):
    history = (H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15)
    grads = (O0, O1, O2, O3, O4, O5, O6, O7, O8, O9, O10, O11, O12, O13, O14, O15)
    _backward(history, P, Q, A, B, W, I, C, G, None, GP, grads, DP, DQ, DA, DB, CO,
              N, S, D, R, BS, BD, BR, HAS_PARTIAL, GAIN_STRIDE, SCALE, False, PARAM_ROWS,
              SCALAR_GAIN, EPS, True)


@triton.jit
def _source_group_backward(H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15,
                           O0, O1, O2, O3, O4, O5, O6, O7, O8, O9, O10, O11, O12, O13, O14, O15,
                           Q, A, B, G0, G1, G2, G3, G4, G5, G6, G7, C0, C1, C2, C3, C4, C5, C6, C7,
                           N: tl.constexpr, S: tl.constexpr,
                           D: tl.constexpr, R: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
                           STRIDE: tl.constexpr, EPS: tl.constexpr, RMS: tl.constexpr, READS: tl.constexpr):
    history = (H0, H1, H2, H3, H4, H5, H6, H7, H8, H9, H10, H11, H12, H13, H14, H15)
    grads = (O0, O1, O2, O3, O4, O5, O6, O7, O8, O9, O10, O11, O12, O13, O14, O15)
    _reduce_history(history, Q, A, B, (G0, G1, G2, G3, G4, G5, G6, G7),
                    (C0, C1, C2, C3, C4, C5, C6, C7), None, grads,
                    N, S, D, R, BD, BR, STRIDE, EPS, RMS, True, READS)


class SourceHistoryGradient(torch.autograd.Function):
    """Reduce all read VJPs into each separate source's gradient buffer."""
    @staticmethod
    def forward(ctx, queries, gain, bias, eps, rms_norm, *history):
        ctx.save_for_backward(queries, gain, bias, *history)
        ctx.eps, ctx.rms_norm = eps, rms_norm
        ctx.set_materialize_grads(False)
        s = len(history)
        n, d = history[0].shape
        return (*(history[0].new_empty(1).expand(n, d) for _ in range(queries.size(0))),
                *(queries.new_empty(1).expand(n, 3, s) for _ in range(queries.size(0))))

    @staticmethod
    def backward(ctx, *up):
        q, gain, bias, *history = ctx.saved_tensors
        s = len(history)
        reads = q.size(0)
        if all(g is None for g in up[:reads]):
            return (None,) * (5+s)
        n, d = history[0].shape
        r = q.size(-1)
        grads = tuple(torch.empty_like(h) for h in history)
        padding = (None,) * (_MAX_BLOCK_HISTORY - s)
        unused = (None,) * (_GROUP_READS - reads)
        read_grads = (*(g.contiguous() if g is not None else None for g in up[:reads]), *unused)
        coeffs = (*(c.contiguous() if c is not None else None for c in up[reads:]), *unused)
        _source_group_backward[(s * n,)](*history, *padding, *grads, *padding, q, gain, bias,
                                      *read_grads, *coeffs,
                                      n, s, d, r, triton.next_power_of_2(d), triton.next_power_of_2(r),
                                      gain.stride(-1) if gain is not None and gain.size(-1)>1 else 0,
                                      ctx.eps, ctx.rms_norm, reads, num_warps=2)
        return None, None, None, None, None, *grads


class SourceRead(torch.autograd.Function):
    """One read with an autograd input and independent output gradient per source position."""

    @staticmethod
    def forward(ctx, partial, last, query, gain, bias, eps, scale, rms_norm, value_edge, score_edge, *history):
        s = len(history)
        n, d = history[0].shape
        r = query.size(-1)
        count = s + (partial is not None)
        dims = (n, s, d, r, triton.next_power_of_2(count), triton.next_power_of_2(d),
                triton.next_power_of_2(r), partial is not None,
                gain.stride(-1) if gain is not None and gain.size(-1) > 1 else 0)
        result = torch.empty_like(history[0])
        weights = query.new_empty((n, count))
        inverse = torch.empty_like(weights) if rms_norm else None
        projection = torch.empty_like(weights) if rms_norm and r >= 128 else None
        updated = torch.empty_like(partial) if last is not None else None
        ctx.grouped = value_edge is not None
        ctx.num_warps = _block_read_warps(dims[4], dims[5])
        padding = (None,) * (_MAX_BLOCK_HISTORY - s)
        _source_forward[(n,)](*history, *padding, partial, last, updated, query, gain, bias,
                              result, weights, inverse, projection, *dims, eps, scale,
                              num_warps=ctx.num_warps)
        ctx.save_for_backward(updated if last is not None else partial, query, gain, bias,
                              weights, inverse, projection, *history)
        ctx.dims, ctx.eps, ctx.scale, ctx.added = dims, eps, scale, last is not None
        ctx.set_materialize_grads(False)
        return result, updated

    @staticmethod
    def backward(ctx, grad_mix, grad_partial):
        n, s, _, r = ctx.dims[:4]
        if grad_mix is None:
            return (grad_partial, grad_partial if ctx.added else None, *(None,) * (8 + s))
        partial, query, gain, bias, weights, inverse, projection, *history = ctx.saved_tensors
        # Distinct stores matter even when two input addresses coincide. PyTorch
        # accumulates these cotangents on their original edges, including views.
        dh = (None,) * s if ctx.grouped else tuple(torch.empty_like(h) for h in history)
        coeffs = query.new_empty((n, 3, s)) if ctx.grouped else None
        dp = torch.empty_like(partial) if partial is not None else None
        dq = torch.empty_like(query)
        param = gain if gain is not None else bias
        rows = n if param is None else param.size(0)
        scalar = gain is not None and gain.size(-1) == 1
        da = _parameter_buffer(query, rows, 1 if scalar else r, ctx.needs_input_grad[3])
        db = _parameter_buffer(query, rows, r, ctx.needs_input_grad[4] and inverse is not None)
        padding = (None,) * (_MAX_BLOCK_HISTORY - s)
        _source_backward[(n,)](*history, *padding, *dh, *padding, partial, query, gain, bias,
                               weights, inverse, projection, grad_mix.contiguous(),
                               grad_partial.contiguous() if grad_partial is not None else None,
                               dp, dq, da, db, coeffs, *ctx.dims, ctx.scale, rows, scalar, ctx.eps,
                               num_warps=ctx.num_warps)
        if inverse is None and ctx.needs_input_grad[4]:
            db = torch.zeros_like(bias)
        return dp, dp if ctx.added else None, dq, da, db, None, None, None, grad_mix if ctx.grouped else None, coeffs, *dh


def train_source_block(history, queries, gain, bias, layers, eps, scale, *,
                       rms_norm=True, query_at=None, group_history_grad=True):
    """Train a block directly on 1–16 contiguous BF16 source tensors, retaining their identities."""
    if not isinstance(history, tuple) or not 1 <= len(history) <= _MAX_BLOCK_HISTORY:
        raise ValueError("expected a tuple of 1 to 16 source tensors")
    first = history[0]
    if any(h.shape != first.shape or h.device != first.device or h.dtype != first.dtype
           or not h.is_contiguous() for h in history):
        raise ValueError("source tensors must be contiguous and have matching shapes, dtypes and devices")
    if not first.is_cuda or first.dtype != torch.bfloat16:
        raise ValueError("source tensors must use CUDA bfloat16")
    d, r = first.shape[-1], queries.shape[-1]
    flat = tuple(h.view(-1, d) for h in history)
    n = flat[0].shape[0]
    gain, bias = _parameter_views(gain, bias, n, r, rms_norm)
    queries = queries.expand(len(layers), n, r)
    if not layers or n == 0 or not supports_source_block(d, r, len(history)):
        raise ValueError("training block is empty or exceeds the native tile capacity")
    edges = []
    grouped = group_history_grad and query_at is None
    for start in range(0, len(layers), _GROUP_READS):
        size = min(_GROUP_READS, len(layers) - start)
        if grouped and size > 1:
            group_queries = queries[start:start + size].contiguous()
            group_edges = SourceHistoryGradient.apply(group_queries, gain, bias, eps, rms_norm, *flat)
            edges.extend(zip(group_edges[:size], group_edges[size:], strict=True))
        else:
            edges.extend(((None, None),) * size)
    detached = tuple(h.detach() for h in flat)
    partial = last = None
    for site, (layer, query) in enumerate(zip(layers, queries.unbind())):
        write = None
        if site == 1:
            partial = last
        elif site > 1:
            if (query_at is None and r >= 128 and last.shape == first.shape
                    and last.dtype == first.dtype and last.device == first.device):
                write = last.reshape(n, d).contiguous()
            else:
                partial = partial + last
        if site and query_at is not None:
            query = query_at(site, last, partial).reshape(n, r)
        if site == 0 and len(history) == 1:
            mixed = first
        else:
            if partial is not None and (partial.shape != first.shape or partial.dtype != first.dtype
                                        or partial.device != first.device):
                raise ValueError("the partial sum must match the shape, dtype and device of a history value")
            p = None if partial is None else partial.reshape(n, d).contiguous()
            edge, coeff = edges[site]
            read_history = flat if edge is None else detached
            mixed, updated = SourceRead.apply(p, write, query.contiguous(), gain, bias,
                                              eps, scale, rms_norm, edge, coeff, *read_history)
            if write is not None:
                partial = updated.view_as(first)
        last = layer(mixed.view_as(first))
    total = last if partial is None else partial + last
    return history + (total,), last
