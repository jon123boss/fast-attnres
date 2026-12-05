# Full-width AttnRes and affine IDLR on H100

Both models use 24 layers, BF16 writers, width 1,024, 16 attention heads, QK normalization, RoPE, and a 2,816-wide SwiGLU. Each update processes two 1,024-token sequences and uses an untied 32,768-token vocabulary, cross-entropy and fused AdamW. The source tuple feeds the original v2.1.0 kernel directly. Both models use the same static full-width terminal read before the LM head.

IDLR uses learned rank-vector gains and biases on both sides, with RMS normalization after each affine transform. Its queries read the group boundary. Its keys read the corresponding source's tail. The comparisons against static routing use nonzero query gains and key biases. Each model uses one over the square root of its routing width as its score scale.

Thirty randomized, interleaved pairs replay warm CUDA graphs on one H100. Every replay starts with the same weights, tokens and AdamW state. Medians are in milliseconds. The bracketed interval is a 95% paired bootstrap interval on the change in latency. Every measured arm produced finite gradients and advanced AdamW exactly once. The timing measures device execution and excludes compilation, data loading and host-to-device transfer.

| History | Reads per group | Control / IDLR rank | Control | IDLR storage and build | Forward + backward, control → IDLR | Paired change | Complete update, control → IDLR | Paired change |
|---|---:|---:|---|---|---:|---:|---:|---:|
| Block | 4 | 1024 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 15.649 → 15.169 | -3.08% [-3.11%, -3.04%] | 17.965 → 17.491 | -2.64% [-2.67%, -2.62%] |
| Block | 8 | 1024 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 14.250 → 14.170 | -0.56% [-0.59%, -0.53%] | 16.563 → 16.489 | -0.46% [-0.49%, -0.43%] |
| Block | 4 | 256 / 256 | v2.1.0 static | list, 2.1.0+idlr.9 | 15.535 → 15.176 | -2.30% [-2.34%, -2.26%] | 17.847 → 17.501 | -1.96% [-1.99%, -1.91%] |
| Block | 4 | 256 / 256 | Learned Q, plain K | list, 2.1.0+idlr.9 | 14.888 → 15.171 | +1.90% [+1.88%, +1.94%] | 17.205 → 17.496 | +1.67% [+1.64%, +1.71%] |
| Block | 8 | 256 / 256 | Learned Q, plain K | list, 2.1.0+idlr.9 | 14.018 → 14.181 | +1.19% [+1.14%, +1.23%] | 16.342 → 16.501 | +1.01% [+0.97%, +1.05%] |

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
