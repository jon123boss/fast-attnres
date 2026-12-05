# Provenance

## Installed .11 training

The H100 ran `2.1.0+idlr.11` with wheel SHA-256
`9a80c87792f3bd20e4c0754cfe5b66c7982a7e4f9ba24f37a08def221201c8ff`. Its ten FP64 training geometries
passed 96 output checks and 3,018 gradient checks. The installed
wheel also passed nine native source-list gradient cases and 26 combinations of
optional transforms, including the normalized scalar-gain derivative.
[Wheel receipt](validation/idlr-measured.json) · [FP64 training results](validation/performance_sources/idlr-installed-oracle.json.gz) · [Source-list gradient checks](validation/performance_sources/idlr-source-list-fp64.json) · [Optional-transform checks](validation/performance_sources/idlr-optional-terms.json.gz)

For the equal-rank, eight-read 24-layer model, the complete training step was
16.353 ms versus 16.469 ms for static v2.1.0. The .11 block-4 full-width
benchmark had started when access to the worker was interrupted. Its timing
and the rest of that queue remain unverified. The performance report identifies
the installed build for every comparison. [Measured H100 comparisons](results/idlr_h100/README.md)

The archived wheel was independently rebuilt byte-for-byte from the
[public source tree](https://github.com/jon123boss/fast-attnres/tree/ce26a42c54923528c1699dc02b5a2708bd6e2d0f) with setuptools 84.2.1, wheel 0.48.0,
pip 23.2.1 and `SOURCE_DATE_EPOCH=1796428800`. With those tools installed, run
`SOURCE_DATE_EPOCH=1796428800 python -m pip wheel --no-deps --no-build-isolation .`
in that checkout. Run `python scripts/verify_idlr_release.py --wheel PATH` in
the current checkout to verify the wheel and its recorded measurements.

## Inference and legacy evidence

The saved inference runs used `2.1.0+idlr.9`, SHA-256
`ebcad4a58657712010d057255e0ddb673411d712e3108f339f138830e95b6ed5`.
The .11 runtime changes the training history-gradient reduction and the
version literal. The inference dispatcher, two-phase kernels and legacy
operators retain their measured bytes. Four packed inference cases passed
fixed-write FP64 replay on .9. Independently evolving nonlinear trajectories
had 26 read elements above the live pointwise bound. Native source-list
inference timings and the 49-source legacy operator timing also come from .9.
[Packed inference evidence](validation/performance_sources/idlr-installed-inference.json.gz) · [Historical .9 qualification](https://github.com/jon123boss/fast-attnres/tree/f7ae5dea3c165e767e66536e3e6e9802a339dcd3/validation)

In the .9 randomized source-list stress test, five eight-replay batches crossed
the scalar query-gain criterion through 1,146,880 replays. The saved inputs
showed cancellation and absolute errors up to 9.76e-6. The public direct
block reached 9.87e-6 on the first three fixtures. [Prior numerical report](https://github.com/jon123boss/fast-attnres/blob/f7ae5dea3c165e767e66536e3e6e9802a339dcd3/PROVENANCE.md)

Run `python scripts/verify_final_release.py` to include the historical v2.1.0
audit. The retained .4 H100 receipt binds the legacy full-rank operator to
its measured source. [Legacy operator proof](validation/performance_sources/idlr4-legacy-h100.json.gz)

Version 2.1.0 adds opt-in multi-query reads to the unchanged single-query
implementation from 2.0.1. The release auditor checks every runtime file against
[the measured multi-query snapshot](results/multiquery_h100/manifest.json), allowing
only the `__version__` literal to change. It independently verifies that historical
single-query runtime files remain unchanged, except the root exports and version.
The current independent oracle combines value and routing adjoints in FP32 before
one BF16 cast. The previous reference, retained at
`validation/historical_oracle_2_0_1.py`, separately rounded both contributions;
its historical measurements are not reinterpreted by this correction.
Compiled source-list validation checks each read against that oracle, then
checks FP32 accumulation of the validated BF16 gradient contributions. This
separates per-read accuracy from cancellation and compiler rounding in the sum;
the independent complete-training-state checks retain their original tolerances.

The [release qualification](results/multiquery_h100/release-qualification.json)
records the H100 PyTorch 2.13 / Triton 3.7.1 checks, installed-package execution,
sanitizers and PyTorch 2.10 minimum-version checks. Its source-bound archive also
retains the failed 2.9 compiler diagnostic and the corrected evaluator failures.

The old contract is retained at `validation/frozen-2.0.1.json`; the active frozen
manifest identifies this release and does not recertify historical measurements.

The new [H100 results](results/multiquery_h100/query_count_steps.json) measure a
four-layer synthetic QK/V fixture on PyTorch 2.10.0 / Triton 3.6.0. They do not
establish MoE training quality or performance on every shape or GPU. The original
single-query H100/B200 results and their normalization-rounding disclosures remain
attached to their measured snapshots.

## Source identity

[`validation/frozen.json`](validation/frozen.json) records the selected source,
validation, and packaging files. The final sweep binds the package and evaluator
in [`configs/bf16_final_sweep.json`](configs/bf16_final_sweep.json). Each worker
verifies its complete source snapshot before qualification. The headline and
smaller-workload phases retain their own exact source identities; the latter
corrects Liger's constant dtype and removes two unused private helpers.
The earlier [`configs/bf16_primary.json`](configs/bf16_primary.json) and its
versioned successors retain their historical source identities.

The shared source-list kernels adapt FLA's
[`fused.py` at 5e02dd3a](https://github.com/fla-org/flash-linear-attention/blob/5e02dd3a7651f5f2797eb8b12bbec401826031e1/fla/ops/attnres/fused.py).
Their upstream MIT attribution remains in the source header and
[`NOTICE`](NOTICE). The public API and packed kernels are project code under
[`LICENSE`](LICENSE).

Full and Block execute the same per-read operator. Sliced routing uses the
last `R` coordinates as keys while retaining width-`D` values and outputs.
The independent [BF16 oracle](validation/oracle.py) defines the tested
normalization, softmax, mixture, and first-order gradient contract. Its active
implementation normalizes keys before the query dot product, using BF16
inputs/outputs and FP32 internal accumulation with autocast disabled.

## External comparisons

The final sweep calls separately supplied native FLA Triton checkpoint 1,
Liger 0.8.2, and Catswe phase 1 implementations. Earlier
campaign adapters for additional alternatives remain in the original source
snapshots; the [historical campaign guide](docs/bf16_campaign.md) describes
restoration and reporting.
Each report records exact source hashes, adapter
changes, runtime, shape restrictions, and correctness failures. A faster
incorrect result does not enter the timing comparison.

Source preparation and native gradient work remain inside the measured call.
Constant unit RMS-weight buffers contain no source-dependent data. Adapters
preserve the native arithmetic; they do not repair a comparator's gradients.
Their custom autograd boundaries disable unused auxiliary gradients, avoiding
zero-fill work introduced by the benchmark wrapper.

[Hilda](https://github.com/kirsten-1/hilda-kernel/tree/c0b4d8a587c5fd06e85d7c057c7224d68ddc35cf)
is pinned at `c0b4d8a587c5fd06e85d7c057c7224d68ddc35cf`. Its native wrapper
caps source count at 32, so the adapter explicitly rejects larger reads. Its
source is supplied externally and is not bundled with this repository.

No external comparator kernel source is redistributed in the package. Each
upstream checkout's own license and notices remain authoritative.

## Measurements

The [final sweep contract](configs/bf16_final_sweep.json) defines five workloads,
the standard and quarter ranks, precision, seeds, and paired timing rounds.
Raw results retain failed and interrupted runs.
All published figures must identify their measured source and workload;
operator latency and complete training-step latency remain separate.

An earlier diagnostic contract used the 1B research architecture: 24 layers, width 1536,
batch 4, accumulation 4, and the original Muon plus AdamW implementation.
Context was reduced to 1024 for every arm on both GPUs to lower control memory
use. Earlier context-2048 reports retain their recorded workload. Synthetic
inputs exclude dataset I/O, logging, and scheduler host work. These measurements
do not reproduce historical training throughput. The final README refresh
instead uses the existing 24-layer headline and 8-layer competitor workloads.

## Historical evidence

The [v1.0.0 release](https://github.com/jon123boss/fast-attnres/tree/v1.0.0)
retains its original source and measurements. Its
[three-seed Full campaign](https://github.com/jon123boss/fast-attnres/tree/v1.0.0/results/compiled_step)
and [adoption screen](https://github.com/jon123boss/fast-attnres/tree/v1.0.0/results/adoption)
use different source bytes and workloads from this continuation. Their raw
reports and manifests remain historical evidence; their speedups are not
relabelled as results for the new kernel.
