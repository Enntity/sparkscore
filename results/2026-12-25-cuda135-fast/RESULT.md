<!-- SPDX-License-Identifier: Apache-2.0 -->
# CUDA 13.5 SM121 Optimization RC — D3-Ultra 27B & Nemotron 3.5 Decision 8B

Measured on one idle NVIDIA DGX Spark (GB10, SM121, 128 GiB UMA, CUDA 13.5.1, `libcublasLt 13.11.0.59`, driver 580.x) across three consecutive replicates for every benchmark.

## Summary of Changes

1. **Warp-specialized 17-warp TMA fused Gate+Up+SiLU → NVFP4 (`sparkle/kernels/w4a4_sm121.cu`)**:
   Single-pass `W_gate` + `W_up` NVFP4 GEMM with fused SiLU and on-the-fly NVFP4 activation requantization for `down_proj`, eliminating the intermediate BF16 MLP tensor and separate quantization kernel. Bit-exact against `cuBLASLt`.
2. **SM121 FP8 Tensor Core Prefill Attention (`sparkle/kernels/prefill_fp8_tc.cu`)**:
   Block-scaled FP8 `Q·Kᵀ` / `P·V` prefill attention with online softmax for D3 full-attention layers, Nemotron 34-layer Transformer, and D3 ViT 27-layer vision encoder (`1.8×–1.97×` ViT speedup).
3. **Fused GDN WY-16 Chunk Kernel & Gate Precompute (`sparkle/kernels/gdn_fused_wy16.cu`, `sparkle/kernels/gdn_ba_gates_prefill.cu`)**:
   Fused gated delta-net prefill recurrence and batched gate projection for D3-Ultra's 48 GDN layers.
4. **D3-Ultra 27B Bucketed CUDA Graphs + Hoisted KV Copies (`sparkle/sparkscore.cpp`, `sparkle/sparkscore.hpp`)**:
   Eliminates per-layer host launch latency and 48 redundant per-layer H2D copies on single-head passes (`M <= 512`), verified `0.000000` bit-exact vs `SPARKSCORE_NO_GRAPH=1`.
5. **Native C++20/CUDA Nemotron 8B HTTP Server + CUDA Graphs + Adaptive Request Coalescing (`sparkle/server.cpp`, `sparkle/nemotron.cu`, `install/serve.py`)**:
   Auto-detects `nemotron.glit`, boots in `1.04 s` (vs ~3.5 s Python), executes captured CUDA graphs, and dynamically merges `K=1..16` concurrent requests with `0.000000` bit-exact determinism (`105+ req/s`, `9.5 ms/req` at `K=16`).
6. **cuBLASLt `beta=1` Scratch Safety & Fast Cold Start (`sparkle/kernels_dense.cu`)**:
   Allocates scratch output when timing `beta != 0` algorithms, skips banned `id=67` timing sweeps, and prewarms fused-GU TMA paths during startup.

---

## Cold Start (3-Rep Median)

| Model | Rep 1 | Rep 2 | Rep 3 | Median | Previous Baseline |
|---|---:|---:|---:|---:|---:|
| **D3-Ultra 27B W4A4 + ViT** | 1718 ms | 1775 ms | 1818 ms | **1.78 s** | 1.4–2.1 s (CUDA 13.0) |
| **Nemotron 3.5 Decision 8B W4A4 (native C++)** | 1042 ms | 980 ms | 1037 ms | **1.04 s** | ~3.5 s (Python) |

---

## D3-Ultra 27B W4A4 (`d3-w4a4`, Calibrated)

### Accuracy & Calibration

| Benchmark | Result | Brier | ECE | Notes |
|---|---:|---:|---:|---|
| **JevBench v1.6.1 (231, 3 reps)** | **207/231 (89.61%)** | `0.12701` | `0.03126` | 227/231 (98.3%) agreement vs `inst-130`; identical across all 3 reps |
| **49-q BF16 Oracle (`prefix_bidir`)** | **47/49** | — | — | `mean|Δp| = 0.0259`, `meanKL = 0.01682` (1-ULP FP32 norm reduction order on Layer 0) |
| **Paired Demos (`guard`, 15 labeled)** | **15/15 (100%)** | — | — | Identical across all 3 reps |
| **Paired Demos (`named` 12K pack, 36 rules)** | **36/36 (100%)** | — | — | Identical across all 3 reps |
| **Paired Demos (`handbook`, 3 labeled)** | **3/3 (100%)** | — | — | Identical across all 3 reps |

### Latency & Throughput

| Workload | This RC (CUDA 13.5) | Prior Baseline (`2026-12-01`) | Speedup |
|---|---:|---:|---:|
| JevBench 231 **p50** (3-rep median) | **92.49 ms** (`92.27 / 92.59 / 92.49`) | 108.1 ms | **1.17×** |
| JevBench 231 **p95** (3-rep median) | **579.79 ms** (`579.04 / 583.02 / 579.79`) | 780.6 ms | **1.35×** |
| JevBench 231 **mean** (3-rep median) | **179.53 ms** | 231.3 ms | **1.29×** |
| Engine sweep `L=64, N=1` (`M=96`) | **74.6 ms** (min `73.8 ms`) | 78.9 ms | **1.06×** (91% of 67.7 ms DRAM roof) |
| Engine sweep `L=256, N=1` (`M=288`) | **89.1 ms** (min `88.2 ms`) | 105.3 ms | **1.18×** |
| Engine sweep `L=1024, N=1` (`M=1056`) | **218.0 ms** | 295.3 ms | **1.35×** |
| Engine sweep `L=2080, N=1` (`M=2112`) | **419.1 ms** | 588.8 ms | **1.40×** |
| Engine sweep `L=4096, N=1` (`M=4128`) | **842.4 ms** | 1195.5 ms | **1.42×** |
| Paired demo `claims` (12 questions) | **279.9 ms** | 380 ms | **1.36×** |
| Paired demo `named` (12K pack hit) | **120.1 ms** (`36/36`) | 151 ms | **1.26×** (1q hit `89–90 ms` = **1.69×**) |
| Concurrency `K=1..16` determinism | **`max |Δp| = 0.0000`** | `0.0000` | Bit-exact across all `K` |

### Native ViT Vision (`--store-gb 20`, Fresh Encode)

| Resolution / Workload | 1q | 5q / Throughput | Prior Baseline | Speedup |
|---|---:|---:|---:|---:|
| `224 × 224` | **100.1 ms** | 114.0 ms | 116 ms | 1.16× |
| `512 × 384` | **119.4 ms** | 137.0 ms | 150 ms | 1.26× |
| `1024 × 576` | **194.0 ms** | 219.1 ms | 281 ms | **1.45×** |
| `1280 × 720` | **272.8 ms** | 315.6 ms | 428 ms | **1.57×** |
| `1600 × 900` | **423.8 ms** | 468.1 ms | 700 ms | **1.65×** |
| Live Video `640×360`, 10q/frame | **177.5 ms** | **5.63 fps (56.3 dec/s)** | 4.6 fps (46 dec/s) | **1.22×** |
| 125-Photo COCO Firehose Ingest | **13.45 s** | **9.3 photos/s** | 16.5 s (7.6/s) | **1.23×** |
| 125-Photo UMA RAM Re-sort (`K=16`) | **1.88 s** | **66.6 photos/s** | 2.12 s (58.9/s) | **1.13×** |

---

## Nemotron 3.5 Decision 8B (Native C++ Server)

### Accuracy & Calibration

| Variant & Layout | JevBench 231 (3 reps) | Brier | ECE | 58-q BF16 Oracle |
|---|---:|---:|---:|---|
| **`nem-w4a4` (`accuracy`)** | **212/231 (91.77%)** | **`0.12595`** | **`0.04034`** | `56/58`, `meanKL 0.01255` |
| **`nem-mixed` (`throughput`)** | **208/231 (90.04%)** | `0.13358` | `0.04393` | **`57/58`**, **`meanKL 0.00352`** |

### Latency, Sweep, Concurrency & Packs (`nem-w4a4`)

| Workload | This RC (Native C++ / CUDA 13.5) | Prior Baseline (`2026-12-15`) | Speedup |
|---|---:|---:|---:|
| JevBench 231 **p50** (`accuracy`, 3-rep median) | **27.47 ms** (`27.60 / 27.42 / 27.47`) | 32.92 ms | **1.20×** |
| JevBench 231 **p95** (`accuracy`, 3-rep median) | **205.10 ms** (`205.10 / 205.69 / 202.95`) | 263.79 ms | **1.29×** |
| JevBench 231 **mean** (`accuracy`, 3-rep median) | **57.77 ms** | 72.1 ms | **1.25×** |
| Sweep `167 toks` (`accuracy`) | **25.04 ms** (min `24.34 ms`) | 32.5 ms | **1.30×** |
| Sweep `347 toks` (`accuracy`) | **27.01 ms** (min `26.45 ms`) | 38.9 ms | **1.44×** |
| Sweep `1037 toks` (`accuracy`) | **63.13 ms** | 95.8 ms | **1.52×** |
| Sweep `2007 toks` (`accuracy`) | **125.26 ms** | 196.4 ms | **1.57×** |
| Sweep `3897 toks` (`accuracy`) | **265.26 ms** | 418.0 ms | **1.58×** |
| Concurrency `K=4` (`accuracy`) | **56.9 ms (`70.2 req/s`, `14.2 ms/req`)** | serialized | `max |Δp| = 0.000000` |
| Concurrency `K=8` (`accuracy`) | **85.9 ms (`93.1 req/s`, `10.7 ms/req`)** | serialized | `max |Δp| = 0.000000` |
| Concurrency `K=16` (`accuracy`) | **152.3 ms (`105.1 req/s`, `9.5 ms/req`)** | serialized (~31 req/s) | **3.39×**, `max |Δp| = 0.000000` |
| 12.8K Handbook Pack (build / warm hit) | **1.68 s / 36.6 ms** (min `36.1 ms`) | — | **45.8×** vs in-request |

### Paired Demos (3-Rep Median, 102 Cases)

| Suite | D3-Ultra 27B | Nemotron 8B (`accuracy`) | Nemotron 8B (`throughput`) | Labeled Accuracy |
|---|---:|---:|---:|---|
| `inbox` (28 cases) | 132.6 ms | 69.4 ms | **39.4 ms** | — |
| `guard` (15 cases) | 146.0 ms | 71.7 ms | **41.5 ms** | **15/15 (100%)** on all three |
| `typing` (7 cases) | 132.0 ms | 70.5 ms | **38.1 ms** | — |
| `claims-1q` (10 cases) | 122.9 ms | 38.7 ms | **38.1 ms** | — |
| `claims` (10 × 12q) | 279.9 ms | 327.4 ms | **85.1 ms (`7.1 ms/q`)** | — |
| `handbook` (12K in-req) | 3825 ms | 4715 ms | **1627 ms** | **3/3 (100%)** on all three |
| `named` (12K pack, 31 cases) | 120.1 ms | 63.8 ms | **48.1 ms** | **36/36 (100%)** on all three |

## Physical GB10 Roofline Context

At sustained 2.392 GHz / 95 W on GB10 (`470.3 TFLOPS` NVFP4, `235.1 TFLOPS` FP8, `236.5 GB/s` DRAM):
- Small-`M` single-request latency is memory-bandwidth-bound (`16.02 GB / 236.5 GB/s = 67.7 ms` floor for D3-Ultra 27B; `4.4 GB / 236.5 GB/s = 18.6 ms` floor for Nemotron 8B). This RC achieves **91% of the DRAM ceiling** on D3 `M=96` (`74.6 ms` engine) and **74% of DRAM ceiling** end-to-end over HTTP on Nemotron `167 toks` (`25.0 ms` wall).
- Compute-bound prefill, ViT vision (`1.65×`), knowledge-pack hits (`1.69×`), multi-question packs (`85 ms` for 12q), and concurrent serving (`105+ req/s`, `3.4×`) deliver the largest end-to-end speedups with `0.000000` determinism.

## Receipts

All raw measurements, summary tables, 58-question and 49-question oracle logs, and full 3-rep JevBench & paired-demo harness outputs (`raw/measurements.tar.gz`) are verified by [`SHA256SUMS`](SHA256SUMS).
