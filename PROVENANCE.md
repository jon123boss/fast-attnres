# Provenance

The installed `2.1.0+idlr.9` H100 wheel passed 10 FP64 training geometries,
96 output checks and 3,018 gradient checks. Its SHA-256 is
`ebcad4a58657712010d057255e0ddb673411d712e3108f339f138830e95b6ed5`. The [receipt](validation/idlr-measured.json) binds
the installed package to the [full oracle](validation/performance_sources/idlr-installed-oracle.json.gz)
by the SHA-256 of its uncompressed JSON.

The wheel can be rebuilt from [commit 8ee7b3a](https://github.com/jon123boss/fast-attnres/tree/8ee7b3a9f9baa2b6cdd1536a5f70abe599b0fbb2).
The public commit and the build receipt's development commit have the same Git tree.
The build used setuptools 84.2.1, wheel 0.48.0, pip 23.2.1 and
`SOURCE_DATE_EPOCH=1796428800`. With those tools installed, run
`SOURCE_DATE_EPOCH=1796428800 python -m pip wheel --no-deps --no-build-isolation .`
from a clean checkout of that commit.

The [optional-term probe](validation/performance_sources/idlr-optional-terms.json.gz)
passed 26 cases at S8, N2048, D1024 and R256, including B8 with a
normalized scalar key gain and disabled bias. The [previous .7 probe](validation/performance_sources/idlr7-optional-terms.json.gz)
records the scalar-gradient error in that release.

A randomized source-list stress test crossed its scalar query-gain error
criterion in five eight-replay batches through 1,146,880 replays. On the
saved inputs, terms with summed absolute magnitude 719 to 974 cancelled.
The scalar gradients differed from independent FP64 replay by 1.26e-6 to
9.76e-6. CPU FP32 autograd also showed cancellation. Direct public-block
replay of the first three inputs gave errors of 1.26e-6 to 9.87e-6.

The [installed inference checks](validation/performance_sources/idlr-installed-inference.json.gz)
cover B4 and B8 at N1 and N256 with eight history sources, width 1024 and rank 64.
Fixed-write FP64 replay passed for both trajectories at all four geometries.
On the independently evolving nonlinear trajectories, 26 read elements
exceeded the live pointwise comparison bound.

Run `python scripts/verify_idlr_release.py --wheel PATH` to verify the measured
archive and `python scripts/verify_final_release.py` to include the historical
v2.1.0 audit. The active verifier also checks the
[.4 legacy H100 result](validation/performance_sources/idlr4-legacy-h100.json.gz).
Earlier measured IDLR releases are available at `e45f20f` (.7), `9a763f4` (.6),
`e7c8721` (.5), `00f6bfc` (.4) and `bb89294` (.3).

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
