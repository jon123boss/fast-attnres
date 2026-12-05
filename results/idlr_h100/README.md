# IDLR training and inference on H100

## Installed .11 training

Both models use 24 layers, BF16 writers, width 1,024, 16 attention heads, QK normalization, RoPE, and a 2,816-wide SwiGLU. Each update processes two 1,024-token sequences and uses an untied 32,768-token vocabulary, cross-entropy and fused AdamW. The source tuple feeds the original v2.1.0 kernel directly. Both models use the same static full-width terminal read before the LM head.

IDLR uses learned rank-vector gains and biases on both sides, with RMS normalization after each affine transform. Its queries read the group boundary. Its keys read the corresponding source's tail. The comparisons against static routing use nonzero query gains and key biases. Each model uses one over the square root of its routing width as its score scale.

Thirty randomized, interleaved pairs replay warm CUDA graphs on one H100. Every replay starts with the same weights, tokens and AdamW state. Medians are in milliseconds. The bracketed interval is a 95% paired bootstrap interval on the change in latency. Every measured arm produced finite gradients and advanced AdamW exactly once. The timing measures device execution and excludes compilation, data loading and host-to-device transfer.

| History | Reads per group | Control / IDLR rank | Control | IDLR storage and build | Forward + backward, control → IDLR | Paired change | Complete update, control → IDLR | Paired change |
|---|---:|---:|---|---|---:|---:|---:|---:|
| Block | 8 | 256 / 256 | v2.1.0 static | list, 2.1.0+idlr.11 | 14.153 → 14.029 | -0.91% [-0.98%, -0.85%] | 16.469 → 16.353 | -0.73% [-0.80%, -0.68%] |

Block history stores completed block sums and the current partial. Full history stores every raw write. The plain IDLR control uses the same dynamic sources and RMS normalization with unit gains and zero biases. Its storage matches the paired learned-affine IDLR arm. The plain-key control learns the same query as the treatment and omits only the key gain and bias.

The installed `2.1.0+idlr.11` wheel has SHA-256 `9a80c87792f3bd20e4c0754cfe5b66c7982a7e4f9ba24f37a08def221201c8ff`. Its source tree is available at [ce26a42](https://github.com/jon123boss/fast-attnres/tree/ce26a42c54923528c1699dc02b5a2708bd6e2d0f).

## Reproduce

Install this checkout with its benchmark dependencies and provide a separate v2.1.0 checkout for the control.

```bash
git worktree add --detach ../fast-attnres-v2.1.0 v2.1.0
python -m pip install '.[benchmark]'
python -m benchmarks.idlr_training --baseline ../fast-attnres-v2.1.0 \
    --reads 8 --rank 256 --baseline-rank 256 --out h100-b8-r256.json
```

Use `--reads 4` for the four-read group, `--rank 64` for narrower IDLR, or `--baseline-rank 256` to compare against static sliced LR-AttnRes. `--history full` keeps every individual write in both arms. Use `--idlr-storage packed` to reproduce packed history and `--baseline-route plain-idlr` to isolate both learned affine transforms. Use `--baseline-route plain-key` to isolate the key transform.

[Individual samples, implementation hashes and configuration](training.json) · [Training benchmark](../../benchmarks/idlr_training.py)

## Eight-read history gradients

The three-arm source benchmark used identical rank-256 block geometry and the same model as above. Across 180 counterbalanced updates, median latency was 16.467 ms for static v2.1.0, 16.489 ms for the .9 wheel and 16.337 ms for the training source in this wheel. The profiler recorded 12 history-gradient reductions in .9 and six with the new kernel. The two IDLR arms had identical scalar loss and passed the full-model gradient comparison. [All paired timings, gradients and profiler counts](history_reduction.json.gz)

## Earlier .9 wheel

The following timings came from the installed .9 wheel on the same H100.
The exact .11 wheel has a measured rank-matched eight-read update above.
Repeat full-width comparisons, four-read training latency, key-only and joint
affine overhead, legacy timing and inference timing on .11 are unverified.

| Reads | Training control | Control update | Affine IDLR .9 update | Paired change |
|---:|---|---:|---:|---:|
| 4 | Full-width v2.1.0 | 17.965 ms | 17.491 ms | −2.64% |
| 8 | Full-width v2.1.0 | 16.563 ms | 16.489 ms | −0.46% |
| 4 | Equal-rank static v2.1.0 | 17.847 ms | 17.501 ms | −1.96% |
| 8 | Equal-rank static v2.1.0 | 16.482 ms | 16.491 ms | +0.06% |

With the dynamic query held fixed, adding learned key gain and bias before RMS
cost 1.67% at four reads and 1.01% at eight reads. Adding both learned transforms
to plain dynamic routing cost 2.14% and 1.71%. These are complete updates with
AdamW. [All .9 paired samples, intervals and synchronized host timings](https://github.com/jon123boss/fast-attnres/tree/f7ae5dea3c165e767e66536e3e6e9802a339dcd3/results/idlr_h100)

### Legacy full-rank operator (.9)

The original API with 49 separate sources, 2,048 tokens and width/rank 1,024 took 248.78 → 239.71 µs for forward plus backward (-3.62% [-3.67%, -3.57%]). Each of the 40 paired observations averages 32 calls. Both arms ran in the same CUDA graph with randomized measurement order, identical inputs and identical launch configurations. The benchmark also changed the shared input and checked both graph orderings against the independent reference. [Raw samples and correctness checks](legacy.json.gz)

### Two-phase inference with a source list (.9)

Each block takes eight separately allocated history sources at width 1,024 and rank 64. It runs alternating causal attention and MLP writers. Each strategy is compiled, checked against the eager direct result, and timed across 36 randomized CUDA-graph rounds. Times cover the whole block.

| Reads | Tokens | Direct (µs) | Two-phase (µs) | Auto (µs) |
|---:|---:|---:|---:|---:|
| 4 | 1 | 84.80 | 64.58 | 64.36 |
| 4 | 256 | 105.98 | 92.34 | 92.43 |
| 8 | 1 | 179.74 | 138.79 | 138.60 |
| 8 | 256 | 212.85 | 178.36 | 178.06 |

[Source-list inference samples and accuracy checks](inference.json) · [Packed inference and fixed-write FP64 replay](../../validation/performance_sources/idlr-installed-inference.json.gz)
