<!-- SPDX-License-Identifier: Apache-2.0 -->
# Results

Each directory is one dated measurement with its receipts (`raw/`) and
`SHA256SUMS`. For publication, the receipts were redacted in two ways
only: the test Spark's admin user name became `user` (in paths such as
`/home/user/...`) and a private host name became `spark-b`. Every
`SHA256SUMS` was recomputed afterwards; hashes recorded inside a harness's
own manifest refer to the unredacted files. Sealed results are never edited; a later result supersedes an
earlier one, and this index says which is current.

| Result | What it measured | Status |
|---|---|---|
| [2026-12-25-cuda135-fast](2026-12-25-cuda135-fast/RESULT.md) | CUDA 13.5 SM121 optimization RC (17-warp TMA fused Gate+Up+SiLU→NVFP4, FP8 TC prefill/ViT, fused GDN WY-16, CUDA graphs, native C++ Nemotron server + coalescing): 3-rep JevBench, sweeps, concurrency, paired demos, packs & vision for both D3-Ultra 27B and Nemotron 8B | **Current** |
| [2026-12-15-nemotron-n1x](2026-12-15-nemotron-n1x/RESULT.md) | Native N1X comparison of D3-Ultra and four Nemotron Decision 8B variants, public JevBench, text demos, GPU profiles and power | Superseded by `2026-12-25-cuda135-fast` |
| [2026-12-15-nemotron-reference](2026-12-15-nemotron-reference/RESULT.md) | NVIDIA BF16 decision probabilities on Metal, both layouts | Reference only. Spark qualification pending. |
| [2026-12-01-glitter-engine](2026-12-01-glitter-engine/RESULT.md) | Native Glitter SM121 engine (`glitter serve-sparkscore`): JevBench ×3 (W4A4 All4 & W4A8), kev ×3, 49-q BF16 oracle, engine sweeps, concurrency `K=1..16`, knowledge packs to 12K, native ViT vision sweep & NVMe spillover | Superseded by `2026-12-25-cuda135-fast` (kept as CUDA 13.0 baseline) |
| [2026-11-18-image-scoring](2026-11-18-image-scoring/README.md) | Image scoring on Atlas: synthetic 40-q & COCO 144-q gates, vision timing, merged image passes | Superseded by Glitter (kept as Atlas image baseline) |
| [2026-11-10-combined-packs](2026-11-10-combined-packs/RESULT.md) | Two knowledge packs in one request, on d3's BF16 runtime: one pack, a pack tree, or packs built apart | **Current**: trees hold, packs built apart leak a rule |
| [2026-11-08-knowledge-packs](2026-11-08-knowledge-packs/RESULT.md) | Knowledge packs on Atlas: rule accuracy, pack vs in-state, latency to 12K pack tokens, the long-key attention kernel | Superseded by Glitter (kept as Atlas baseline) |
| [2026-11-07-release-replication](2026-11-07-release-replication/RESULT.md) | Clean Atlas install replication: byte-identical weights, JevBench ×3, oracle, engine, merged vs solo, refusals | Superseded by Glitter (kept as Atlas baseline) |
| [2026-11-07-d3-ultra-w4a4](2026-11-07-d3-ultra-w4a4/RESULT.md) | Atlas W4A4 baseline: JevBench ×3, kev, Decision Index sample, engine sweep, concurrency, BF16 oracle | Superseded by Glitter (kept as Atlas baseline) |
| [2026-11-07-activation-formats](2026-11-07-activation-formats/RESULT.md) | Which 4-bit formats keep d3-ultra's accuracy (MXFP4, NVFP4, two-term) | Current. Its `scripts/` ran on the development setup, not `start.sh`. |
| [2026-11-07-d3-ultra-final-latency](2026-11-07-d3-ultra-final-latency/RESULT.md) | W4A8 latency (16K arena) | Current for `--precision w4a8`. Its "defaults" are no longer the defaults. |
| [2026-11-07-d3-ultra-final-accuracy](2026-11-07-d3-ultra-final-accuracy/RESULT.md) | W4A8 accuracy: kev, Decision Index sample | Current for `--precision w4a8`. Its "release candidate" is now the W4A8 option. |
| [2026-11-06-d3-ultra-nvfp4-lowp](2026-11-06-d3-ultra-nvfp4-lowp/RESULT.md), [-bf16mma](2026-11-06-d3-ultra-nvfp4-bf16mma/RESULT.md), [-nvfp4](2026-11-06-d3-ultra-nvfp4/RESULT.md) | Earlier d3-ultra kernels; the d3 BF16 runtime baseline | Superseded, except the BF16 runtime row (633 ms, 91.3%), which is the baseline. |
| [2026-11-06-knowline-*](2026-11-06-knowline-35b-a3b-gen1.5-nvfp4/RESULT.md) | KnowLine-35B-A3B, the earlier candidate | Superseded by d3-ultra. Kept as a baseline. |
| [2026-11-06-zero-shot-qwen3.6-35b-a3b-nvfp4](2026-11-06-zero-shot-qwen3.6-35b-a3b-nvfp4/RESULT.md) | Stock Qwen3.6-35B-A3B, zero-shot | Baseline. |

The current engine pin is [Enntity/glitter](https://github.com/Enntity/glitter)
in `install/glitter-source.json`; historical Atlas baselines name commits on
[Enntity/atlas](https://github.com/Enntity/atlas).
