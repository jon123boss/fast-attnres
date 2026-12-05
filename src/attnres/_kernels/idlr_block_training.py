"""Direct block reads over packed history and the optional current block sum."""
import torch
import triton
import triton.language as tl


@triton.jit
def _values(H, P, s, n, cols, N: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
            HAS_PARTIAL: tl.constexpr):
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
                S: tl.constexpr, HAS_PARTIAL: tl.constexpr, ACCUMULATE: tl.constexpr):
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
             SCALE: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    s, d, r = tl.arange(0, BS), tl.arange(0, BD), tl.arange(0, BR)
    valid = s < S + HAS_PARTIAL
    raw = tl.load(_values(H, P, s, n, D-R+r, N, D, S, HAS_PARTIAL),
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
    v = tl.load(_values(H, P, s, n, d, N, D, S, HAS_PARTIAL),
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
def _parameter_grad(DEST, grad, n, r, N: tl.constexpr, R: tl.constexpr, ROWS: tl.constexpr):
    if DEST is not None:
        if ROWS == N:
            tl.store(DEST + n*R+r, tl.sum(grad, 0), r < R)
        else:
            tl.atomic_add(DEST + (n % ROWS)*R+r, tl.sum(grad, 0), r < R, sem="relaxed")


@triton.jit
def _backward(H, P, Q, A, B, W, I, C, G, GH, GP, DH, DP, DQ, DA, DB, CO, N: tl.constexpr,
              S: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BS: tl.constexpr,
              BD: tl.constexpr, BR: tl.constexpr, HAS_PARTIAL: tl.constexpr,
              GAIN_STRIDE: tl.constexpr, SCALE: tl.constexpr, ACCUMULATE: tl.constexpr,
              PARAM_ROWS: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    s, d, r = tl.arange(0, BS), tl.arange(0, BD), tl.arange(0, BR)
    valid = s < S + HAS_PARTIAL
    v = tl.load(_values(H, P, s, n, d, N, D, S, HAS_PARTIAL),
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
    raw = tl.load(_values(H, P, s, n, D-R+r, N, D, S, HAS_PARTIAL),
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
            dx = sigma[:, None]*(q[None, :] - key*projection[:, None])
        else:
            dk = ds[:, None]*q[None, :]
            projection = tl.sum(dk*key, 1)/R
            dx = inv[:, None]*(dk - key*projection[:, None])
    tail = tl.load(G + n*D + D-R+r, r < R, 0).to(tl.float32)
    if CO is None:
        _store_grad(DH, DP, GH, GP, s, n, d, w[:, None]*g[None, :], d < D-R,
                    N, D, S, HAS_PARTIAL, ACCUMULATE)
        _store_grad(DH, DP, GH, GP, s, n, D-R+r, w[:, None]*tail[None, :] + dx*gain,
                    r < R, N, D, S, HAS_PARTIAL, ACCUMULATE)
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
    _parameter_grad(DA, dx*raw, n, r, N, R, PARAM_ROWS)
    _parameter_grad(DB, dx, n, r, N, R, PARAM_ROWS)


@triton.jit
def _history_backward(H, Q, A, B, G0, G1, G2, G3, C0, C1, C2, C3, GH, DH,
                      N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                      BD: tl.constexpr, BR: tl.constexpr, GAIN_STRIDE: tl.constexpr, EPS: tl.constexpr,
                      RMS_NORM: tl.constexpr):
    s = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)
    d, r = tl.arange(0, BD), tl.arange(0, BR)
    off = (s*N + n)*D
    raw = tl.load(H + off + D-R+r, r < R, 0).to(tl.float32)
    key, gain = _key_affine(raw, A, B, r, R, GAIN_STRIDE)
    if RMS_NORM:
        key *= tl.rsqrt(tl.sum(key*key, 0)/R + EPS)
    value_grad = tl.full((BD,), 0., tl.float32)
    tail_grad = tl.full((BR,), 0., tl.float32)
    query_sum = tl.full((BR,), 0., tl.float32)
    correction = 0.
    grads = (G0, G1, G2, G3)
    coeffs = (C0, C1, C2, C3)
    for j in tl.static_range(4):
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
    tl.store(DH + off+d, value_grad, d < D-R)
    if RMS_NORM:
        query_sum -= key*correction
    tl.store(DH + off+D-R+r, tail_grad + gain*query_sum, r < R)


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
        _history_backward[(s, n)](history, queries, gain, bias,
                                  *(g.contiguous() if g is not None else None for g in read_grads),
                                  grad_history.contiguous() if grad_history is not None else None,
                                  dh, n, s, d, r, triton.next_power_of_2(d), triton.next_power_of_2(r),
                                  gain.stride(-1) if gain is not None else 0, ctx.eps, ctx.rms_norm, num_warps=2)
        return dh, None, None, None, None, None


def _chain_history(history):
    # Histories larger than this benefit from a streaming gradient reduction.
    return history.numel() * history.element_size() <= 32 * 1024**2


class BlockRead(torch.autograd.Function):
    """Return the mix, the optional history-gradient link and the optional new block sum."""

    @staticmethod
    def forward(ctx, history, partial, last, query, gain, bias, eps, scale, value_edge=None, score_edge=None, rms_norm=True):
        s, n, d = history.shape
        r = query.shape[-1]
        count = s + (partial is not None)
        dims = (n, s, d, r, triton.next_power_of_2(count), triton.next_power_of_2(d),
                triton.next_power_of_2(r), partial is not None, gain.stride(-1) if gain is not None else 0)
        weights = query.new_empty((n, count))
        inverse = torch.empty_like(weights) if rms_norm else None
        projection = torch.empty_like(weights) if rms_norm and r >= 128 else None
        result = history.new_empty((n, d))
        updated = torch.empty_like(partial) if last is not None else None
        ctx.grouped = value_edge is not None
        _forward[(n,)](history, partial, last, updated, query, gain, bias, result, weights, inverse, projection,
                       *dims, eps, scale, num_warps=2 if ctx.grouped and s >= 9 else 1)
        ctx.save_for_backward(history, updated if last is not None else partial, query, gain, bias,
                              weights, inverse, projection)
        ctx.added = last is not None
        ctx.dims, ctx.scale = dims, scale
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

        def parameter_buffer(needed):
            if not needed:
                return None
            if rows == n:
                return torch.empty_like(query)
            return query.new_zeros((rows, query.shape[-1]))

        da = parameter_buffer(ctx.needs_input_grad[4])
        db = parameter_buffer(ctx.needs_input_grad[5]) if inverse is not None else None
        carry = grad_history.contiguous() if grad_history is not None else None
        grad_mix = grad_mix.contiguous()
        _backward[(n,)](history, partial, query, gain, bias, weights, inverse, projection,
                                     grad_mix, carry,
                                     grad_partial.contiguous() if grad_partial is not None else None,
                                     dh, dp, dq, da, db, coeffs,
                                     *ctx.dims, ctx.scale, carry is not None, rows,
                                     num_warps=1)
        if inverse is None and ctx.needs_input_grad[5]:
            db = torch.zeros_like(bias)
        return dh, dp, dp if ctx.added else None, dq, da, db, None, None, grad_mix if ctx.grouped else None, coeffs, None


def train_block(history, queries, gain, bias, layers, eps, scale, *, rms_norm=True, query_at=None):
    """Visit sublayers in causal order, carrying one block sum and the last raw write."""
    s, d = history.shape[0], history.shape[-1]
    flat = history.view(s, -1, d)
    n, r = flat.shape[1], queries.shape[-1]
    grouped = (query_at is None and len(layers) == 4
               and (n, d, r) == (2048, 1024, 256) and 7 <= s <= 12)
    chain_history = not grouped and _chain_history(history)
    # Thirty-two FP32 rows replace 2,048 token rows on the measured H100 rank-256 path.
    use_shards = (n, d, r) == (2048, 1024, 256) and not torch.are_deterministic_algorithms_enabled()
    rows = 32 if use_shards else n
    if gain is not None:
        gain = gain.float().expand(rows, r)
    if bias is not None:
        bias = bias.float().expand(rows if rms_norm else 1, r)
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
