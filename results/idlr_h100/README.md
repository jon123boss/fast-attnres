# Full-width AttnRes and affine IDLR on H100

Both models use 24 layers, BF16 writers, width 1,024, 16 attention heads, QK normalization, RoPE, and a 2,816-wide SwiGLU. Each update processes two 1,024-token sequences and uses an untied 32,768-token vocabulary, cross-entropy and fused AdamW. The source tuple feeds the original v2.1.0 kernel directly. Both models use the same static full-width terminal read before the LM head.

IDLR uses learned rank-vector gains and biases on both sides, with RMS normalization after each affine transform. Its queries read the group boundary. Its keys read the corresponding source's tail. The comparisons against static routing use nonzero query gains and key biases. Each model uses one over the square root of its routing width as its score scale.

Thirty randomized, interleaved pairs replay warm CUDA graphs on one H100. Every replay starts with the same weights, tokens and AdamW state. Medians are in milliseconds. The bracketed interval is a 95% paired bootstrap interval on the change in latency. Every measured arm produced finite gradients and advanced AdamW exactly once. The timing measures device execution and excludes compilation, data loading and host-to-device transfer.

| History | Reads per group | Control / IDLR rank | Control | IDLR storage and build | Forward + backward, control → IDLR | Paired change | Complete update, control → IDLR | Paired change |
|---|---:|---:|---|---|---:|---:|---:|---:|
| Block | 4 | 1024 / 256 | v2.1.0 static | packed, 2.1.0+idlr.7 | 15.678 → 15.024 | -4.17% [-4.19%, -4.15%] | 17.991 → 17.348 | -3.57% [-3.59%, -3.55%] |
| Block | 8 | 1024 / 256 | v2.1.0 static | packed, 2.1.0+idlr.7 | 14.256 → 14.080 | -1.23% [-1.26%, -1.20%] | 16.574 → 16.398 | -1.03% [-1.06%, -1.01%] |

Block history stores completed block sums and the current partial. Full history stores every raw write. The plain IDLR control uses the same dynamic sources and RMS normalization with unit gains and zero biases. Its storage matches the paired learned-affine IDLR arm.

## Reproduce

Install this checkout with its benchmark dependencies and provide a separate v2.1.0 checkout for the control.

```bash
git worktree add --detach ../fast-attnres-v2.1.0 v2.1.0
python -m pip install '.[benchmark]'
python -m benchmarks.idlr_training --baseline ../fast-attnres-v2.1.0 \
    --reads 4 --rank 256 --out h100-b4-r256.json
```

Use `--reads 8` for the eight-read group, `--rank 64` for narrower IDLR, or `--baseline-rank 256` to compare against static sliced LR-AttnRes. `--history full` keeps every individual write in both arms. Use `--idlr-storage packed` to reproduce packed history and `--baseline-route plain-idlr` to isolate both learned affine transforms.

[Individual samples, implementation hashes and configuration](training.json) · [Training benchmark](../../benchmarks/idlr_training.py)
