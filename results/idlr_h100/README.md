# Full-width AttnRes and affine IDLR on H100

Both models use 24 layers, BF16 writers, width 1,024, 16 attention heads, QK normalization, RoPE, and a 2,816-wide SwiGLU. Each update processes two 1,024-token sequences and uses an untied 32,768-token vocabulary, cross-entropy and fused AdamW. The source tuple feeds the original v2.1.0 kernel directly. Both models use the same static full-width terminal read before the LM head.

IDLR uses learned rank-vector gains and biases on both sides, with RMS normalization after each affine transform. Its queries read the group boundary. Its keys read the corresponding source's tail. The comparisons against static routing use nonzero query gains and key biases. Each model uses one over the square root of its routing width as its score scale.

Thirty randomized, interleaved pairs replay warm CUDA graphs on one H100. Every replay starts with the same weights, tokens and AdamW state. Medians are in milliseconds. The bracketed interval is a 95% paired bootstrap interval on the change in latency. Every measured arm produced finite gradients and advanced AdamW exactly once. The timing measures device execution and excludes compilation, data loading and host-to-device transfer.

| History | Reads per group | Control / IDLR rank | Control | IDLR storage and build | Forward + backward, control → IDLR | Paired change | Complete update, control → IDLR | Paired change |
|---|---:|---:|---|---|---:|---:|---:|---:|
| Block | 4 | 1024 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 15.649 → 15.169 | -3.08% [-3.11%, -3.04%] | 17.965 → 17.491 | -2.64% [-2.67%, -2.62%] |
| Block | 8 | 1024 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 14.250 → 14.170 | -0.56% [-0.59%, -0.53%] | 16.563 → 16.489 | -0.46% [-0.49%, -0.43%] |
| Block | 4 | 256 / 256 | Plain IDLR | list, 2.1.0+idlr.9 | 14.816 → 15.169 | +2.41% [+2.37%, +2.45%] | 17.129 → 17.495 | +2.14% [+2.10%, +2.18%] |
| Block | 4 | 256 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 15.535 → 15.176 | -2.30% [-2.34%, -2.26%] | 17.847 → 17.501 | -1.96% [-1.99%, -1.91%] |
| Block | 4 | 256 / 256 | Learned Q, plain K | list, 2.1.0+idlr.9 | 14.888 → 15.171 | +1.90% [+1.88%, +1.94%] | 17.205 → 17.496 | +1.67% [+1.64%, +1.71%] |
| Block | 8 | 256 / 256 | Plain IDLR | list, 2.1.0+idlr.9 | 13.888 → 14.164 | +1.96% [+1.92%, +1.99%] | 16.206 → 16.486 | +1.71% [+1.68%, +1.74%] |
| Block | 8 | 256 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 14.166 → 14.171 | +0.05% [+0.01%, +0.09%] | 16.482 → 16.491 | +0.06% [+0.03%, +0.09%] |
| Block | 8 | 256 / 256 | Learned Q, plain K | list, 2.1.0+idlr.9 | 14.018 → 14.181 | +1.19% [+1.14%, +1.23%] | 16.342 → 16.501 | +1.01% [+0.97%, +1.05%] |

## Synchronized wall time

Here Python calls each compiled group. The complete update includes host dispatch and waiting for AdamW to finish. State restoration and data loading remain outside the timed region. Use `--timing host` to reproduce.

| History | Reads per group | Control / IDLR rank | Control | IDLR storage and build | Forward + backward, control → IDLR | Paired change | Complete update, control → IDLR | Paired change |
|---|---:|---:|---|---|---:|---:|---:|---:|
| Block | 4 | 1024 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 48.495 → 28.175 | -42.11% [-44.93%, -39.21%] | 51.727 → 31.415 | -39.59% [-42.34%, -36.81%] |
| Block | 8 | 1024 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 42.027 → 23.356 | -44.13% [-45.29%, -42.88%] | 45.237 → 26.678 | -40.84% [-41.96%, -39.64%] |

Block history stores completed block sums and the current partial. Full history stores every raw write. The plain IDLR control uses the same dynamic sources and RMS normalization with unit gains and zero biases. Its storage matches the paired learned-affine IDLR arm. The plain-key control learns the same query as the treatment and omits only the key gain and bias.

The installed `2.1.0+idlr.9` wheel has SHA-256 `ebcad4a58657712010d057255e0ddb673411d712e3108f339f138830e95b6ed5`. Its source tree is available at [8ee7b3a](https://github.com/jon123boss/fast-attnres/tree/8ee7b3a9f9baa2b6cdd1536a5f70abe599b0fbb2).

## Reproduce

Install this checkout with its benchmark dependencies and provide a separate v2.1.0 checkout for the control.

```bash
git worktree add --detach ../fast-attnres-v2.1.0 v2.1.0
python -m pip install '.[benchmark]'
python -m benchmarks.idlr_training --baseline ../fast-attnres-v2.1.0 \
    --reads 4 --rank 256 --out h100-b4-r256.json
```

Use `--reads 8` for the eight-read group, `--rank 64` for narrower IDLR, or `--baseline-rank 256` to compare against static sliced LR-AttnRes. `--history full` keeps every individual write in both arms. Use `--idlr-storage packed` to reproduce packed history and `--baseline-route plain-idlr` to isolate both learned affine transforms. Use `--baseline-route plain-key` to isolate the key transform.

[Individual samples, implementation hashes and configuration](training.json) · [Training benchmark](../../benchmarks/idlr_training.py)

## Legacy full-rank operator

The original API with 49 separate sources, 2,048 tokens and width/rank 1,024 took 248.78 → 239.71 µs for forward plus backward (-3.62% [-3.67%, -3.57%]). Each of the 40 paired observations averages 32 calls. Both arms ran in the same CUDA graph with randomized measurement order, identical inputs and identical launch configurations. The benchmark also changed the shared input and checked both graph orderings against the independent reference. [Raw samples and correctness checks](legacy.json.gz)

## Two-phase inference with a source list

Each block takes eight separately allocated history sources at width 1,024 and rank 64. It runs alternating causal attention and MLP writers. Each strategy is compiled, checked against the eager direct result, and timed across 36 randomized CUDA-graph rounds. Times cover the whole block.

| Reads | Tokens | Direct (µs) | Two-phase (µs) | Auto (µs) |
|---:|---:|---:|---:|---:|
| 4 | 1 | 84.80 | 64.58 | 64.36 |
| 4 | 256 | 105.98 | 92.34 | 92.43 |
| 8 | 1 | 179.74 | 138.79 | 138.60 |
| 8 | 256 | 212.85 | 178.36 | 178.06 |

[Source-list inference samples and accuracy checks](inference.json) · [Packed inference and fixed-write FP64 replay](../../validation/performance_sources/idlr-installed-inference.json.gz)

## Eight-read follow-up

A candidate build, `2.1.0+idlr.11`, combined the two history-gradient reductions
at eight reads. Against the equal-rank static kernel, the candidate used
16.353 ms per complete device update compared with 16.469 ms for v2.1.0 over
30 pairs. The paired change was −0.73% (95% interval −0.80% to −0.68%).
A separate experiment compared three arms over 180 interleaved updates. Its
model gradient checks passed and the profiler counted six history reductions
across the model, down from twelve in .9. The earlier sections report the
.9 build shipped on this revision. [Paired samples, model gradients and profiler counts](history_reduction.json.gz)
