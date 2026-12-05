# Static, dynamic, and projected routing

`attnres_routed` configures keys and queries independently and returns a full-width mixture. See `attnres.idlr.IDLRBlock` for the boundary-shared block schedule.

## Block route configuration

`IDLRBlock(rank, reads, query=IDLRRoute(...), key=IDLRRoute(...))` registers
the selected parameters on the module. Each side evaluates `gain * feature +
bias`, followed by RMS normalization over the rank when `rms_norm=True`.
The source of a query and the way its features are extracted are independent.

| Query source | First read in a group | Subsequent reads | Historical prefix can be batched |
| --- | --- | --- | --- |
| `"boundary"` (default) | Raw write at group entry | Same group-entry write | Yes |
| `"latest"` | Raw write at group entry | Raw output of the preceding sublayer | No |
| `"value"` | Most recent completed history value | Running sum of writes in block mode, most recent individual write in full mode | No |
| `"static"` | Per-read bias vector | Bias vector for that read | Yes |

With unnormalized keys, a finite common key bias cancels in the softmax and
has an exact zero gradient. Both phases center this shift before scoring.
A NaN or infinite bias gives a NaN log mass. A single-source read returns
its value directly, and a subsequent merge uses the recorded log mass.

The embedding is both the initial history value and the initial boundary.
A static query with `bias=False` is zero and gives uniform finite-score mixing.
Static queries have no input gain or projection. Block keys accept
`source="value"` and use each source's own value, including the block partial
when present. Leaving `source=None` selects the default for that side.

Without projection, dynamic query features are `source[..., -2*rank:-rank]`
and key features are `value[..., -rank:]`. For either side, specify
`project_from=D` to learn one `[rank,D]` weight shared across reads in
that block. The full source is projected before gain, bias and normalization.
Direct blocks project the immutable history together once. Later reads project
the current partial in block mode or each newly available write in full mode.
A boundary-query projection also runs once per group.

`gain="scalar"` and `gain="vector"` create trainable gains. `gain=None`
omits that parameter and uses identity gain. `bias=False` omits that
parameter and adds zero. Query gains initialize to zero, query biases to
a normal distribution with standard deviation 0.02, key gains to one and
key biases to zero. `shared_gain` and `shared_bias` tie the corresponding
query parameters across sites. An explicit route selects its own gain shape;
`vector_gain` and `vector_key_gain` configure sides whose route is omitted.
The default state dict supports strict loading of existing checkpoints.

All training strategies execute direct causal reads. On supported compiled
H100 block geometries, value-tail keys use the fused trainer with precomputed
queries or a fresh per-site query. Projected keys use `attnres_routed` with
explicit projected key features. Under `eval()` and disabled gradients,
`strategy="two_phase"` batches all predictable queries against the entry
history and merges each newly available suffix on demand. `prepare` and
`read` expose the same operation. Static and boundary queries support it,
including projected features and disabled affine or normalization options.
Latest and value queries use `"direct"` or `"auto"`; an explicit inference
request for a two-phase prefix with either raises `ValueError`.



## Equation

At each carried batch/token position, let `v_s` be a full-width source value,
`z_s^K` its routing input, and `z^Q` the routing input from the latest sublayer
output. Both routing inputs have width `R`. The operator computes:

```text
x_s^K   = c_K * z_s^K + d_K
k_s     = b_K + a_K * norm_K(x_s^K)

x^Q     = c_Q * z^Q + d_Q
q       = b_Q + a_Q * norm_Q(x^Q)

logit_s = scale * dot(k_s, q)
p_s     = softmax(logit, axis=source)_s
y       = sum_s p_s * v_s
```

Here `*` means scalar multiplication or elementwise multiplication; it is not
exponentiation. Each normalization is independently either:

```text
RMSNorm(x) = x / sqrt(sum_j x_j**2 / R + eps)
```

or the identity. Normalization runs across the routing width `R`, never across
sources or tokens. Its affine parameters are exactly the explicit `a,b,c,d`;
there is no additional learned RMSNorm weight.

Values and the output retain width `D`. There is no output normalization,
source-count correction, implicit temperature, or automatic `1/sqrt(R)` factor.
The default `scale` is `1.0`. Specify `scale=R**-0.5` if that is the desired
architecture.

## API and storage

```python
from attnres import RoutingTransform, attnres_routed

transform = RoutingTransform(
    a=1.0, b=0.0, c=1.0, d=0.0,
    rms_norm=True,
    projection=None,
)

output = attnres_routed(
    values,
    latest,
    rank=64,
    key=transform,
    query=transform,
    layout="auto",
    key_inputs=None,
    query_input=None,
    eps=2**-23,
    scale=1.0,
    backend="auto",
)
```

Both omitted transforms default to `RoutingTransform()`, including
`rms_norm=True` for both sides.

| Argument | Shape / meaning |
| --- | --- |
| `values` | Packed `[S,...,D]`, or an ordered list/tuple of `S` tensors `[...,D]` |
| `latest` | The latest sublayer output `[...,D]`, explicitly supplied for a dynamic sliced/projected query |
| `rank` | Integer `R`, with `1 <= R <= D` |
| Each `a,b,c,d` | Python real scalar, scalar tensor, `[1]` tensor, or `[R]` tensor |
| `projection` | Optional weight `[R,D]`, applied before `c*z+d` |
| `key` | One shared transform, or a list/tuple of `S` source-specific transforms |
| `key_inputs` | Optional raw routing features `[S,...,R]`, or `S` tensors `[...,R]` |
| `query_input` | Optional raw routing features `[...,R]` for the latest output |
| Output | `[...,D]` |

The CUDA path accepts BF16 values and latest outputs. Tensor coefficients,
projection weights, and externally supplied routing inputs may be BF16 or
FP32, on the values device. All tensors in a `key_inputs` sequence must use the
same dtype. The source envelope is `1 <= S <= 129`, `1 <= D <= 8192`, with
positive carried dimensions. Noncontiguous views and repeated source tensors
are supported; source multiplicity is preserved.

The CUDA output uses BF16. First-order gradients return in the corresponding
input tensor's dtype, so FP32 parameters receive FP32 gradients. Routing
normalization, logits, softmax, and the mixture use FP32 internal arithmetic.
The projection preparation disables ambient autocast and produces FP32 raw
routing features. PyTorch owns those GEMMs and their weight gradients.

`eps` must be a finite positive real scalar; `scale` and Python coefficients
must be finite real scalars. Tensor contents are not copied to the CPU or read
with `.item()` for validation. Finite storage values can still overflow
intermediate floating-point arithmetic; this is not a clamping operator.

## Sliced inputs: split and shared tails

Keys use the last `R` coordinates of every source. The query slice comes from
`latest`, not from an inferred last source or a Block aggregate.

| Layout | Key input | Query input | Condition |
| --- | --- | --- | --- |
| `"auto"` | `v_s[..., D-R:D]` | `latest[..., D-2*R:D-R]` | `R` is even and `2*R < D` |
| `"auto"` otherwise | `v_s[..., D-R:D]` | `latest[..., D-R:D]` | All other valid ranks |
| `"split"` | `v_s[..., D-R:D]` | `latest[..., D-2*R:D-R]` | Requires even `R` and strictly `2*R < D` |
| `"shared_tail"` | `v_s[..., D-R:D]` | `latest[..., D-R:D]` | Any valid rank |

For example, `D=1024,R=64` with automatic/split routing takes query coordinates
`896:960` and key coordinates `960:1024`. The boundary `R=D/2` does **not**
satisfy the requested strict split condition: automatic routing uses a shared
tail, and explicit `"split"` raises an error. Odd ranks automatically use a
shared tail.

```python
# Dynamic query and keys, with independently optional normalization.
read = attnres_routed(
    sources, latest_writer_output,
    rank=64,
    layout="split",
    key=RoutingTransform(rms_norm=True),
    query=RoutingTransform(a=0.25, b=query_bias, rms_norm=False),
    scale=64**-0.5,
)

# Both sides use their own last R coordinates.
shared = attnres_routed(
    sources, latest_writer_output, rank=64, layout="shared_tail",
)
```

## Static sides and mixtures

A **Python literal** `a=0` makes a side exactly the static vector `b`. Its
source input, projection, normalization, `c`, and `d` are unused. For a static
query, `latest` can be omitted:

```python
static_query = RoutingTransform(a=0.0, b=learned_query)
read = attnres_routed(sources, rank=64, query=static_query)
```

When `learned_query` is BF16 `[R]`, the keys use the unchanged default transform,
and no external features are supplied, `backend="auto"` delegates to the
original `attnres(sources, learned_query, ...)` path. It passes the original
source and query tensors without repacking them. `backend="triton"` explicitly
selects the new implementation, including its inference specialization.

A tensor `a` containing zeros remains a dynamic, differentiable gate. This is
the appropriate initialization for learning an initially inactive dynamic
component:

```python
gate = torch.nn.Parameter(torch.zeros(64, device="cuda", dtype=torch.float32))
query = RoutingTransform(a=gate, b=learned_query)
read = attnres_routed(sources, latest_writer_output, rank=64, query=query)
```

Although the forward query initially equals `learned_query`, the derivative
with respect to `gate` depends on the normalized latest output and is retained.
Replacing the tensor gate with the literal `0.0` would remove that learning
path. Statically unused inputs need not receive a materialized zero gradient;
their gradients may be `None`.

Vector gates allow different coordinates to have different static/dynamic
mixtures. Source-specific transforms also allow static and dynamic keys in
the same read:

```python
keys = (
    RoutingTransform(a=0.0, b=embedding_key),
    RoutingTransform(a=key_gate, b=block_bias, rms_norm=True),
    RoutingTransform(a=1.0, b=0.0, rms_norm=False),
)
read = attnres_routed(
    (embedding, completed_block, partial_block),
    latest_writer_output,
    rank=64,
    key=keys,
    query=RoutingTransform(a=query_gate, b=query_bias),
)
```

The supplied key sequence must match the number and order of sources.

Repeated equivalent transforms use the shared fused path. A sequence qualifies
when every transform has the same normalization flag and literal coefficients,
and every tensor coefficient and projection is the **same tensor object** in
each entry. Reusing one `RoutingTransform` object across sources is sufficient:

```python
key_transform = RoutingTransform(a=shared_key_gate, c=1.2)
keys = [key_transform] * len(sources)
# The routing implementation treats this as key=key_transform.
```

This metadata check does not read tensor contents or synchronize with the GPU.
Separate parameters with equal current values, or distinct views of shared
storage, remain separate source-specific transforms. Canonicalizing a shared
configuration preserves its shared gradient edges and avoids unnecessary
heterogeneous key preparation. It does not cache features between calls.

### Two expressivity facts

A **shared** additive key bias `b_K` shifts every source logit by the same
number `scale * dot(b_K,q)`. Source softmax cancels that shift, so this bias is
a null direction in exact arithmetic. The routed operator centers a shared
outer bias before scoring, preserving score differences and an explicit zero
gradient for finite bias values. A source-specific `b_K,s` can change the routing.

Similarly, if all sources share one fully static key, all logits are equal and
the output is the arithmetic mean of the supplied values. Distinct static
source keys avoid that degeneracy and let a dynamic query select among them.
When a shared static key reaches the fused inference kernel, the kernel uses
this mean directly after evaluating the first score. It retains the
`exp(score - score)` factor so nonfinite logits continue to propagate instead
of being hidden by an unconditional finite mean. Training retains the softmax
backward path and its gradient edges. Tensor gates containing zeros are never
classified as static by this optimization.

## Parameter ownership

`RoutingTransform` is an immutable configuration, not an `nn.Module`. Passing
a tensor preserves its autograd edge; it does not register that tensor with
an optimizer or a model state dictionary. Register learned tensors on the
owning module:

```python
import torch
from torch import nn
from attnres import RoutingTransform, attnres_routed


class DynamicResidualRead(nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.rank = rank
        self.query_gate = nn.Parameter(torch.zeros(rank))
        self.query_bias = nn.Parameter(torch.zeros(rank))
        self.key_scale = nn.Parameter(torch.ones(()))  # scalar parameter
        self.key_shift = nn.Parameter(torch.zeros(rank))  # vector parameter

    def forward(self, sources, latest):
        return attnres_routed(
            sources, latest, rank=self.rank,
            key=RoutingTransform(c=self.key_scale, d=self.key_shift),
            query=RoutingTransform(a=self.query_gate, b=self.query_bias),
            layout="auto",
            scale=self.rank**-0.5,
        )


reader = DynamicResidualRead(64).cuda()  # coefficients remain FP32
# Sources and latest use the public CUDA BF16 storage contract.
```

There is no implicit key/query cache. Reusing external features is the caller's
graph and lifetime decision. A feature computed from old writer activations or
old weights is not automatically refreshed by a later call.

## Two kinds of projected routing

### Projection from the existing full-width value

Set `projection=W` to form `z = F.linear(value, W)` with `W` shaped `[R,D]`.
The affine transform and optional RMS normalization follow that projection.
Key and query weights are independent:

```python
read = attnres_routed(
    sources, latest_writer_output,
    rank=64, layout="projected",
    key=RoutingTransform(projection=W_key),
    query=RoutingTransform(projection=W_query, a=query_gate, b=query_bias),
    scale=64**-0.5,
)
```

This key is a function of the already-produced value. It adds `D*R` parameters
per projection. It does not reproduce a writer that emits independent value
and key coordinates from a wider hidden representation.

Projections can be enabled on just one side. With `layout="auto"`,
`"shared_tail"`, or `"split"`, the layout selects the slice only for sides
without projections or supplied features. Explicit `"projected"` instead
requires a projection or supplied features for every dynamic side; static
sides are exempt.

### Writer-emitted projected LR-AttnRes keys

A projected LR writer can emit `[D+R]` coordinates from its own hidden input,
then separate value and routing features. Supply those raw features through
`key_inputs`; the operator does not project them a second time:

```python
# writer_hidden: [S,...,H]
# W_writer: [D+R,H], owned by the writer module
joint = torch.nn.functional.linear(writer_hidden, W_writer)
values = joint[..., :D]
raw_keys = joint[..., D:D+R]

read = attnres_routed(
    values,
    rank=R,
    layout="projected",
    key_inputs=raw_keys,
    query=RoutingTransform(a=0.0, b=learned_query),
)
```

The additional writer parameters are `H*R`, which need not equal `D*R`.
`key_inputs` are ordinary differentiable tensors; gradients return through the
joint writer projection and any shared producer graph.

`query_input` similarly accepts already-projected raw features from the latest
output. It can replace `latest`:

```python
read = attnres_routed(
    values,
    rank=R, layout="projected",
    key_inputs=raw_keys,
    query_input=raw_query_from_latest,
    key=RoutingTransform(a=key_gate),
    query=RoutingTransform(a=query_gate, b=query_bias),
)
```

Supplied features are `z` **before** `c*z+d`, normalization, and `b+a*...`.
To supply final, already-transformed keys, use the identity transform
`RoutingTransform(rms_norm=False)`. A supplied input and a projection weight
on the same side are rejected, preventing accidental double projection.

## Full and Block scheduling

The caller continues to own source assembly, Block sums, and boundaries:

```python
full = attnres_routed(
    (embedding, *writer_outputs),
    latest_writer_output,
    rank=R,
)

block_sources = completed if partial is None else (*completed, partial)
block = attnres_routed(
    block_sources,
    latest_writer_output,
    rank=R,
)
```

For Block routing, an implicit key is derived from each supplied Block value,
including a partial sum if present. The dynamic query still comes from the
latest individual writer output. A Block sum and the latest writer output are
different tensors and are never silently substituted for each other. At a
boundary where no writer exists yet, the caller supplies the intended initial
query input, such as the embedding, or chooses a static query.

## Gradients and precision boundaries

For a single normalized transform, write
`x=c*z+d`, `rho=1/sqrt(mean(x*x)+eps)`, and `u=x*rho`. Given the gradient `g`
of `b+a*u`, its derivatives are:

```text
db = g
da = g * u
h  = g * a
dx = rho * (h - u * sum_j(h_j*u_j)/R)  # with RMSNorm
dx = h                                # without RMSNorm
dc = dx * z
dd = dx
dz = dx * c
```

Scalar parameter gradients additionally sum over the feature dimension.
Shared key parameters sum over sources and carried positions; query parameters
sum over carried positions. The fused path uses deterministic FP32 partials
and reductions, with no atomic parameter accumulation.

Frozen tensor coefficients still participate in the forward calculation and
in gradients of the source/query inputs. They do not allocate coefficient
gradient outputs or tokenwise parameter partials. The adapter records each
coefficient's `requires_grad` flag before entering the custom operator and
carries those flags through its autograd context. Backward therefore uses the
intended flags even when compilation passes detached runtime inputs. Only
trainable coefficient gradients are returned internally; the autograd wrapper
restores `None` for frozen entries. Repeated uses of one trainable tensor retain
their ordinary PyTorch gradient accumulation.

For the residual mixture, with incoming gradient `g_y`:

```text
dlogit_s = p_s * dot(g_y, v_s - y)
dq       = scale * sum_s dlogit_s * k_s
dk_s     = scale * dlogit_s * q
dv_s     = p_s * g_y + implicit_key_pullback_s
```

The kernel saves the unrounded FP32 mixture for this backward formula; using
the BF16 output instead would change the derivative. On the shared implicit
key path, the routing and direct-value derivatives meet before a single BF16
gradient store. For value-derived projections and heterogeneous implicit keys,
a common FP32 source staging tensor serves both branches so they still meet
before the source's BF16 cast when a source gradient is required. In inference
and for frozen source inputs, that full-width staging is unnecessary and is
omitted; projection arithmetic still uses FP32. A latest-output alias or repeated source remains
an ordinary separate PyTorch argument edge.

The CUDA implementation supports first-order autograd only. Its registered
backward raises an explicit error for double backward. The explicit PyTorch
reference is available for higher-precision finite-difference and gradcheck
work; it is not a performance substitute for the CUDA kernel.

## Execution cost and memory

The shared sliced path at ordinary routing ranks computes affine transforms
and optional RMSNorm in registers, streams the source values through an online
softmax mixture, and does not materialize a transformed key bank or dynamic
query bank. There is an explicit wide-rank exception: at `R >= 2048`, if any
semantically used affine coefficient is a tensor, preparation evaluates both transforms
into FP32 feature tensors before an identity-transform fused mixer. This also
applies to frozen tensor coefficients and inference. It avoids a register-spill
cliff observed in offline compilation, at the cost of additional preparation
and feature storage. It is not a measured latency optimum.
Source lists of at most eight tensors use direct pointers; longer lists use pointer
metadata. Unsupported flattening strides can require a contiguous copy of the
affected tensor. These are implementation facts, not latency measurements.

Backward uses at least eight warps when the padded routing rank is at least
`2048`, at least four coefficients are vector tensors, and at least one of
those vector tensors belongs to the key. The existing `R>=2048` geometry is
unchanged. It also uses at least eight warps for `R=64` with
`D>2048` when `D` is not a power of two. These narrow launch adjustments address
register spills found in offline SM90/SM100 assembly; forward retains its own
launch geometry. For example, all-vector affine `R=2047` remains fused and uses
eight backward warps rather than entering the `R>=2048` preparation path.
Lighter affine configurations retain four warps: increasing their warp count
indiscriminately introduced small spills in an intermediate compiler probe.
These choices have
not been validated as GPU latency optima.

The forward kernel initializes its online-softmax accumulator from the first
source, then runs the general recurrence over the remaining sources. This
removes the first iteration's unnecessary rescaling of an empty mixture.
The first score is still evaluated, and its `exp(score - score)` factor
preserves the original recurrence's nonfinite-logit behavior. A single-source
read consequently has no remaining source loop. Shared-static inference also
skips repeated key/query dot products and softmax updates, as described above.

The richer modes have explicit additional costs:

| Mode | Additional work / storage |
| --- | --- |
| Shared sliced transform below the wide-rank exception | Narrow key/query loads and register arithmetic; no projected feature tensors |
| `R >= 2048` with a semantically used tensor coefficient | FP32 prepared keys and query; full-width shared source staging only when source gradients require an implicit key/value join |
| Writer-emitted `key_inputs` | Reads the caller's raw `[S,...,R]` feature tensors; no value-derived key GEMM |
| Shared projection from values | Key GEMM and FP32 raw keys; shared FP32 full-width source staging when source gradients are required |
| Heterogeneous per-source transforms | PyTorch preparation of transformed keys; shared FP32 source staging when dynamic keys depend on those values and source gradients are required |
| Equivalent shared transforms supplied as a sequence | Same shared route as a single transform; no heterogeneous preparation merely because the caller used a list/tuple |
| Query projection | Query GEMM and FP32 raw query features |
| All-static heterogeneous keys or externally supplied raw keys | Their independent graph edges do not require full-width FP32 source staging |

For `N` carried positions, a key projection from values has approximately
`2*S*N*D*R` forward multiply/add FLOPs, and a query projection has approximately
`2*N*D*R`. Backward adds input and weight GEMMs. These algebraic counts exclude
affine/normalization work and do not predict kernel latency or Tensor Core
utilization. The routing reductions themselves are not large matrix GEMMs.

### Training auxiliaries

The shared fused forward stores:

| Saved tensor | FP32 bytes |
| --- | ---: |
| Unrounded mixture `[N,D]` | `4*N*D` |
| Source logits `[S,N]` | `4*S*N` |
| Softmax maximum and inverse denominator `[2,N]` | `8*N` |

When no gradient is required, the inference specialization allocates and writes
none of these tensors. Relative to the **same new forward with auxiliaries**,
this removes `4*N*(D+S+2)` bytes of auxiliary storage and stores. It is not a
measured reduction in GPU time, and it is not an asserted comparison with every
legacy shape-dependent route.

For the shared fused backward, let `P` be the sum of widths of **trainable**
tensor coefficient entries: each scalar tensor requiring a gradient contributes
`1`, each vector tensor requiring a gradient contributes `R`, and frozen tensors
and Python literals contribute `0`. Statically unused fields are also removed.
The tokenwise parameter partials require `4*N*P` bytes. The upper bound with all
eight coefficient entries as trainable vectors is `P=8*R`. An entry used in
multiple coefficient positions contributes at each position; ordinary PyTorch
autograd subsequently accumulates the corresponding gradients. If no
coefficient is trainable, no parameter-partial buffer or parameter-reduction
launch is needed.

For example, `N=8192,R=64` and all eight trainable vector coefficients require **16 MiB**
for those FP32 parameter partials alone. This is a byte-count derivation, not
a measured allocation peak. Large reductions may add a smaller second-stage
FP32 buffer. Projection/heterogeneous preparation and PyTorch autograd can save
additional tensors beyond the shared fused auxiliaries.

Freezing all eight vector coefficients at `N=2048,R=64` removes **4 MiB** of
parameter-partial storage compared with the earlier implementation, which also
allocated partials for frozen tensors. This does not remove their forward
loads or change source/query derivatives, and it is not a measured speedup.

Choosing sliced routing, writer-emitted keys, scalar coefficients where the
model permits them, and only the trainable affine factors required by the
experiment makes these costs explicit. The implementation does not promise
that every more expressive option is free or faster.
