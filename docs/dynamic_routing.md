# Static, dynamic, and projected routing

Register one `IDLRBlock` per group of sublayers on your model. This example uses
eight reads, 256 routing coordinates and a learned vector gain on each side.
Move the enclosing model to CUDA and pass BF16 embeddings and writer outputs.

```python
from attnres import IDLRBlock, IDLRRoute, IDLRState

# In __init__
affine = IDLRRoute(gain="vector")
self.router = IDLRBlock(rank=256, reads=8, query=affine, key=affine, scale=256**-0.5)

# In forward, after the token embedding
state = IDLRState.from_embedding(embedding, storage="list")
state = self.router.step(state, self.sublayers)  # eight writers in execution order
```

Pass the returned state to the next group's router. The embedding supplies the
first boundary. Each subsequent boundary is the preceding group's final raw
write. All eight reads use that boundary's `[..., -512:-256]` coordinates,
and each read learns its own query gain and bias. Each history value supplies
its own `[..., -256:]` key coordinates. The same immutable `affine` configuration
creates separate query and key parameters.

Compile the model for fused training. The same `step` call selects inference
under `model.eval()` and `torch.inference_mode()`. For a plain RMS key, pass
`key=IDLRRoute(gain=None, bias=False)`. Add `rms_norm=False` to use the raw
slice. Each side can set these three options independently.

## Partitioning by block count

For `L` sublayers and `B` history blocks, block `j` ends after
`ceil(j * L / B)` writes. Build each router with its group's read count.
`IDLRState` carries the final raw write into the next group, so the query
boundary follows the partition. With 48 writes, eight blocks give six reads
per group. Twelve blocks give four reads per group.

```python
from torch import nn
from attnres import IDLRBlock, IDLRState

# In __init__, with 1 <= num_blocks <= len(sublayers)
ends = [(len(sublayers) * j + num_blocks - 1) // num_blocks
        for j in range(1, num_blocks + 1)]
self.sublayer_groups = nn.ModuleList(
    nn.ModuleList(sublayers[start:end])
    for start, end in zip([0, *ends[:-1]], ends)
)
self.routers = nn.ModuleList(
    IDLRBlock(rank=rank, reads=len(group)) for group in self.sublayer_groups
)

# In forward
state = IDLRState.from_embedding(embedding, storage="list")
for router, group in zip(self.routers, self.sublayer_groups):
    state = router.step(state, group)
```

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

`IDLRState.from_embedding(x, storage="list")` starts with `(x,)`.
Each step returns a tuple and preserves source order, storage and repeated
entries. The packed form starts with `x.unsqueeze(0)`. Both forms accept the
same routes, full or block history, and inference strategies.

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
parameter and adds zero. Query gains and biases initialize to zero. Key gains
initialize to one and key biases to zero. `shared_gain` and `shared_bias` tie the corresponding
query parameters across reads within a block. To tie gains across blocks too,
assign the same parameter to their `query_gain` before creating the optimizer.
An explicit route selects its own gain shape;
`vector_gain` and `vector_key_gain` configure sides whose route is omitted.
The default state dict supports strict loading of existing checkpoints.

Training computes each read when its writer input is needed. On supported compiled
H100 block geometries, value-tail keys use the fused trainer with precomputed
queries or a fresh per-site query. Projected keys use `attnres_routed` with
explicit projected key features. Under `eval()` and disabled gradients,
`strategy="two_phase"` batches all predictable queries against the entry
history and merges each newly available suffix on demand. `prepare` and
`read` expose the same operation. Static and boundary queries support it,
including projected features and disabled affine or normalization options.
Latest and value queries need the preceding write, so choose `"direct"` or `"auto"` for those sources.

## One read with caller-owned parameters

`attnres_routed(values, latest, rank=R, key=..., query=...)` accepts a packed
BF16 tensor `[S,...,D]` or an ordered sequence of BF16 tensors `[...,D]`.
It returns one BF16 tensor `[...,D]`. The public CUDA envelope is 1–129
sources, width 1–8192 and `1 <= R <= D`. Repeated sources and noncontiguous
views are supported. Supply the latest raw sublayer output explicitly for a
sliced query. The caller may assemble all historical writes or pass completed
block sums followed by the current partial sum.

Each side takes a `RoutingTransform`. Its four coefficients allow a static
offset or a gate *after* normalization as well as the gain and bias *inside*
normalization used by IDLR. The functional equivalent of `IDLRRoute` uses
the inner coefficients `c` and `d`.

```python
from attnres import RoutingTransform, attnres_routed

read = attnres_routed(
    sources, boundary, rank=64, layout="split",
    key=RoutingTransform(c=key_gain, d=key_bias),
    query=RoutingTransform(c=query_gain, d=query_bias),
    scale=64**-0.5,
)
```

For each side the transform computes `b + a * norm(c * features + d)`.
Defaults are `a=c=1`, `b=d=0` and RMS normalization along the rank dimension.
Set `rms_norm=False` for the identity. The output weights are
`softmax(scale * dot(query, key_s))` over sources. The default score scale is
one. A positive `eps` is added to the mean square before taking the inverse
square root. Each coefficient can be a Python scalar, a scalar tensor or a
rank vector. Register learned tensors on the caller's module.

| Functional API option | Semantics |
| --- | --- |
| `layout="split"` | Keys use the final rank coordinates, queries the preceding rank. The functional API requires even rank and `2*R < D` for this layout. The block API supports adjacent slices for any `2*R <= D`. |
| `layout="shared_tail"` | Both sides use the final rank coordinates of their respective sources. |
| `layout="auto"` | Selects split when its conditions hold, otherwise shared tail. |
| `projection=W` | Applies a learned `[R,D]` matrix to the full source before its transform. Either side can have its own weight. |
| `key_inputs`, `query_input` | Supply raw features shaped `[S,...,R]` or `[...,R]` before the transform. This also supports keys emitted alongside values by a writer. Choose either supplied features or a projection for each side. |
| `layout="projected"` | Every dynamic side supplies projected inputs or a projection weight. |
| `key=(transform_0, ...)` | Assign a separate transform to each source in order. Passing the same transform to all sources shares its parameters and their gradients. |

A literal `a=0.0` produces the static outer bias `b`. An initially zero
trainable tensor retains its gradient and can learn an input-dependent gate.
For a static BF16 query and default keys, `backend="auto"` can dispatch to the
original `attnres(values, learned_query)` kernel. A common outer key bias
cancels across the source softmax. A distinct per-source bias can affect it.

The operator accumulates scores and mixtures in FP32. Routing coefficients,
raw features and projection weights can be BF16 or FP32 on the values device.
First-order gradients return in each input's dtype. Projection GEMMs run with
ambient autocast disabled. A source projection costs approximately
`2*S*N*D*R` forward FLOPs for `N` token positions, and a query projection
costs `2*N*D*R`. Sliced features avoid both GEMMs.

The general shared sliced kernel keeps the transforms in registers at ordinary
ranks. Very wide ranks with tensor coefficients, heterogeneous source transforms,
and projected features can require extra FP32 intermediates. Training saves
the quantities needed by backward. Inference can discard them. On the fused
H100 block path, `torch.use_deterministic_algorithms(True)` selects per-token
parameter gradients in place of sharded atomic accumulation.
