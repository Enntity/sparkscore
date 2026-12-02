<!-- SPDX-License-Identifier: Apache-2.0 -->
# The engine

SparkScore runs on [Glitter](https://github.com/Enntity/glitter) — a native
C++20/CUDA SM121 inference runtime — in a single process (`glitter serve-sparkscore`)
that handles HTTP/1.1, BPE tokenization, `d3-ultra` prompt rendering, knowledge
& image pack storage, 27-layer ViT vision encoding, and single-pass scoring with
zero Python proxy overhead.

SparkScore's out-of-tree Glitter Sparkle (`sparkle/`) builds against the
model-agnostic [Glitter](https://github.com/Enntity/glitter) core SDK
(`find_package(Glitter REQUIRED)`). It implements clean-room Apache-2.0 SM121
Gated DeltaNet (`gdn_chunk_tc.cu`), TMA-backed paged 128-row GQA attention
(`prefill_paged_rows128.cu`), and W4A8/FP8 prefill kernels alongside Blackwell
`cuBLASLt` NVFP4 All4 projections, 100%-coalesced warp-row swizzled NVFP4
quantizers, slotless branching without tail replay, UMA+NVMe FP8 pack storage,
a native ViT tower, and an adaptive multi-request coalescing scheduler.

## Where the code is

- **SparkScore Sparkle:** `sparkle/` in this repository (`sparkle/CMakeLists.txt`
  links `Glitter::runtime` and installs `libglitter_sparkle_sparkscore.so`).
- **Glitter Core Pin:** `install/glitter-source.json` pins public
  `Enntity/glitter` by exact commit and git tree hash (`install/build.sh`
  verifies `HEAD^{tree}` before building).
- **Target:** `gb10 / sm_121a / qwen3.8-27b / nvfp4`. d3-ultra is a Qwen3.8-27B
  hybrid (64 layers: 48 Gated DeltaNet + 16 full attention, hidden size 5120)
  with a 27-layer Qwen3.5/3.8 ViT vision tower (`hidden_size=1152`, 16 heads,
  `head_dim=72`).
- **Build time:** ~30 seconds from source on one DGX Spark (C++20 + CUDA 13.0
  only; no Rust, Cargo, or CUTLASS).
- **Cold start:** `install/serve.py` packs the Hugging Face NVFP4 safetensors
  checkpoint once into a 256-byte-aligned `.glit` bundle (~16.02 GiB for W4A4
  All4 + ViT, ~18.9 GiB for W4A8 + ViT) cached under `/packs`. Every subsequent
  start streams weights via parallel `pread` directly into one contiguous GPU
  slab in ~0.6 s and starts listening in **~1.4 s** (vs ~60 s on Atlas).

## Core score-pass architecture

Every row in a pass multiplies against the 27B weights, so pass latency is
governed by the weight-read floor (~16.0 GiB at ~234 GB/s ≈ 68 ms for All4) plus
per-row compute (~49 GFLOP/row).

| Design | Weight reads | Rows computed |
|---|---:|---|
| One prompt per question | N | N·L + Σ q_i |
| Cached state, then one batched pass of questions | 2 | L + Σ q_i |
| Atlas score pass (with KV tail replay) | 1 | L + Σ (q_i + r), r < 16 |
| **Glitter score pass (slotless + partial tail KV copy)** | **1** | **L + Σ q_i (zero tail replay)** |

### Key optimizations over Atlas

1. **Full `cuBLASLt` NVFP4 All4 (`--all-fp4`, default):**
   - MLP (`gate_proj` + `up_proj` fused `[2*I, H/2]` + `down_proj`), full
     attention (`qkv` + `o`), and GDN (`in_proj_qkvz` + `out_proj`) all run on
     Blackwell `cuBLASLt` NVFP4 (`VEC16_UE4M3`, 128×4 swizzled scales).
   - Shrinks resident weights from 18.1 GiB → **16.02 GiB** (including the 27-layer
     ViT) and lifts long-pass compute throughput above 175 TFLOPS.
   - Coalesced warp-row quantizers (`quant_fp4_swz_tiled`,
     `silu_mul_quant_fp4_swz_tiled`, `residual_add_rms_norm_quant_fp4_swz`,
     `gated_rms_norm_quant_fp4_swz`, `sigmoid_gate_mul_quant_fp4_swz`) load
     contiguous `uint4` bursts with optimal `inv_ga=(2.0, 4.0)` avoiding E4M3
     saturation on Qwen3.8 outliers (49-q BF16 oracle mean KL **0.01170**,
     20.7% lower than Atlas W4A4's `0.01475`).
   - Eliminated Blackwell PDL early-entry `launch_dependents` races with
     `cuBLASLt` NVFP4 for **100% bit-exact determinism** across repeated runs
     and concurrent batches.
2. **W4A8 precision mode (`--precision w4a8`):**
   - Packs `--layout custom` and runs W4A8 MLP + W8A8 FP8 attention/GDN kernels
     for closest BF16 fidelity (`48/49` oracle agreement, mean KL `0.00680`,
     JevBench `91.34%`, Brier `0.1135`, p50 `145.2 ms`).
3. **Slotless branching & zero tail replay:**
   - Branches read their head's final GDN/conv state in place without allocating
     per-branch SSM slots (removing Atlas's 32-slot batch cap).
   - Partial tail KV blocks (< 16 rows) are copied on-device via a tiny batched
     `copy_kv_partial_blocks_kernel` instead of replaying state tail rows inside
     every branch.
4. **Fused attention prep & GPU FP32 readout:**
   - Single fused kernel performs QKV-gate split + offset-from-1 Q/K RMSNorm +
     interleaved 3D MRoPE + paged KV scatter.
   - Final hidden rows are gathered on GPU, RMSNorm'd, and dotted in exact FP32
     against the 255-code readout table (`readout.safetensors`) before copying
     only the compact per-option logits to host.

## Multi-question & concurrent scaling (`ScoreBatchScheduler`)

Glitter runs one dedicated GPU scheduler thread on one primary CUDA stream:
- **Solo requests** pay 0 µs coalescing delay.
- **Concurrent requests** automatically coalesce into a single shared forward
  pass (up to 16,384 tokens / 128 branches per pass; giant requests split across
  passes while reusing the prefix pack once).
- **Identical-prefix deduplication** merges concurrent requests sharing the same
  prefix into one head stream with shared KV/GDN state.
- **Bit-exact invariance:** Every request produces identical probabilities
  whether run alone or merged with up to 16 concurrent requests
  (`max |Δp| = 0.000000`).

Measured with `tools/sparkscore/bench/concurrency.py` (300-token distinct
prefixes, 4 branches × 40 tokens = 460 rows/request):

| Concurrent `K` | Atlas W4A4 all done | **Glitter W4A4 all done** | Merged per pass | `max \|Δp\| vs solo` |
|---:|---:|---:|---:|---:|
| 1 | 202 ms | **132 ms** | 1 | `0.0000` |
| 2 | — | **245 ms** | 2 | `0.0000` |
| 4 | 731 ms | **529 ms** | 3 | `0.0000` |
| 8 | — | **1,056 ms** | 7 | `0.0000` |
| 16 | 2,984 ms | **1,972 ms** | 14 | `0.0000` |

## Knowledge packs, image packs & native ViT

- **FP8 Pack Store (`pack_store.cpp`, `kernels_pack.cu`):** Stores compressed
  FP8 E4M3 GDN states (`[48, 48, 128, 128]`), BF16 3-tap conv histories, and
  FP8 E4M3 KV caches in 4096B-aligned UMA pinned host memory (`cudaHostAllocMapped`,
  directly GPU-readable on GB10 without staging copies), recycled via an RAII
  `PackSlabPool` to eliminate `cudaHostAlloc`/`cudaFreeHost` page-pinning stalls.
  Evicted packs spill asynchronously to NVMe (`--store-dir`, `--store-disk-gb`)
  and reload concurrently on HTTP worker threads (`POSIX_FADV_DONTNEED`),
  overlapping NVMe reads with active GPU passes (**58–60 photos/s** RAM re-sort,
  **52.4 photos/s** true cold-SSD NVMe re-sort, `max |Δp| = 0.000000`).
- **Knowledge packs (`results/2026-12-01-glitter-engine`):**
  - 1,179 pack tokens: **110.5 ms** p50 (vs 374.2 ms in-state, 164.9 ms on Atlas),
    35/35 rules, 118/120 vs BF16, **mean KL `0.0079`** (vs `0.0151` on Atlas).
  - 3,272 pack tokens: **118 ms** p50 (vs 949 ms in-state, 155 ms on Atlas), 35/35 rules.
  - 12,051 pack tokens: **151 ms** p50 (vs 4,021 ms in-state, 191 ms on Atlas), 35/35 rules.
- **Native ViT (`vision.cpp`, `kernels_vision.cu`):**
  - Native PNG (`zlib`), JPEG (`libjpeg-turbo`), and WebP (`libwebp`) decoding
    with exact Qwen `smart_resize`.
  - GPU 2-pass separable Catmull-Rom bicubic resize + SigLIP normalization +
    temporal-dup patchify, GPU bilinear `pos_embed` + 2D RoPE, batched 27-block
    ViT (`cuBLASLt` BF16+bias + FlashAttention `HD=72` + spatial merger), 3D MRoPE,
    and inline FP8 image pack caching (`remember=true`).

## Performance summary (W4A4 All4 vs Atlas W4A4)

| Benchmark | Atlas W4A4 | **Glitter W4A4 (All4)** | Speedup |
|---|---:|---:|---:|
| Cold start (warm `.glit`) | ~60 s | **1.4 s** | **~42×** |
| Engine 96 rows | 101 ms | **78.6 ms** | 1.28× |
| Engine 288 rows (JevBench p50) | 139 ms | **104.1 ms** | 1.34× |
| Engine 1,056 rows | 372 ms | **310.5 ms** | 1.20× |
| Engine 2,112 rows (N = 2) | 788 ms | **583.5 ms** | 1.35× |
| Engine 4,128 rows | 1,579 ms | **1,145.0 ms** | 1.38× |
| 1,300 tok × 12 questions | 520 ms | **439.7 ms** | 1.18× |
| JevBench v1.6.1 p50 / p95 | 146 / 1,050 ms | **107.6 / 803.6 ms** | **1.36× / 1.31×** |
| Vision 224×224 (1q / 5q) | 132 / 192 ms | **98.6 / 125.9 ms** | **1.34× / 1.52×** |
| Vision 512×384 (1q / 5q) | 185 / 261 ms | **127.1 / 159.7 ms** | **1.46× / 1.63×** |
| Vision 1024×576 (1q / 5q) | 329 / 434 ms | **281.7 / 320.0 ms** | **1.17× / 1.36×** |
| Vision 1600×900 (1q / 5q) | 773 / 899 ms | **698.4 / 773.4 ms** | **1.11× / 1.16×** |
| Vision held pack (any res, 1q) | ~100 ms | **74.5–78.5 ms** | **~1.3×** |
| Photo firehose fresh (125 COCO, 16 inflight) | 5.3–6.0 img/s | **7.0–7.7 img/s** | **~1.3×** |
| Photo firehose RAM re-sort (125–250 COCO) | 33–37 img/s | **58–60 img/s** | **1.68×** |
| Photo firehose cold-SSD NVMe re-sort (125 COCO) | 31.5–34 img/s | **52.4 img/s** | **1.60×** |
| Video (`watch.html`, 640×267, 10q/frame) | 3.0–3.7 fps (~600 ms) | **4.6 fps (218 ms lag)** | **1.38× (2.7× lag)** |

## Accuracy vs d3-ultra BF16 runtime

| Build | 49-q Oracle agree | 49-q Mean KL | JevBench v1.6.1 Acc | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Glitter W4A4 All4 (default) | 47/49 | **0.01170** | 90.91% (210/231) | 0.1190 | **0.0269** |
| Glitter W4A8 (`--precision w4a8`) | **48/49** | **0.00680** | **91.34% (211/231)** | **0.1135** | 0.0416 |
| Atlas W4A4 (previous) | 47/49 | 0.01475 | 90.91% (210/231) | 0.1175 | 0.0289 |
| d3-ultra BF16 runtime | 49/49 | 0.00000 | 91.34% (211/231) | 0.1170 | 0.0290 |
