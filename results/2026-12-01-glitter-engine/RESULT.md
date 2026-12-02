<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# SparkScore on Glitter: native SM121 engine and standalone HTTP server

SparkScore has migrated from Atlas (`Enntity/atlas`) + Python HTTP harness to a
single native C++20/CUDA SM121 process (`glitter serve-sparkscore`) built from
`Enntity/glitter`. This receipt records the verified accuracy, calibration,
latency, concurrency, knowledge-pack, vision, and cold-start results on one
NVIDIA DGX Spark (GB10, SM121).

## Setup

- **Engine:** `Enntity/glitter`, branch `feat/sparkscore-engine`, commit
  `bac9fd06882325cbc177c79ca0687ce674d26418` (tree
  `7fced4fb545e6af464ec10a4da8acf38cd444c4c`), pinned in
  `install/glitter-source.json` (core accuracy/latency suites recorded on
  `c804d59e`; `bac9fd06` adds thread-safe `dlopen` image decoder init,
  pinned-slab recycling, and concurrent caller-thread NVMe read-ahead with
  identical scoring math and kernels).
- **Target:** `gb10 / sm_121a / qwen3.8-27b / nvfp4` (CUDA 13.0, C++20,
  `cuBLASLt` NVFP4 All4 + W4A8 fallback).
- **Checkpoint:** `Enntity/d3-ultra-NVFP4` packed into a 256B-aligned `.glit`
  bundle (`16.02 GiB`, 1,248 tensors including 333 ViT tensors for W4A4 All4;
  `--layout custom` for `--precision w4a8`).
- **Serve flags:** `--model-id sparkscore-d3 --temperature choice=1.636,noul=2.366,score=1.588 --packs 8 --max-tokens 16384 --max-branches 128 --max-concurrent 16`
  (knowledge-pack `g3g4`/`g4_speed`/`g5_long` and vision sweeps run without
  `--temperature` to compare directly against d3's BF16 runtime, matching prior
  receipts).
- **Cold start (warm `.glit`):** `1.32–1.54 s` wall (`0.58–0.61 s` weight load
  for `16.02 GiB` + 27-layer ViT), vs ~60 s on Atlas.
- **Hardware:** one DGX Spark (GB10), 2026-12-01.

## JevBench v1.6.1 public items (231), three runs + W4A8

| Engine / Build | Accuracy | Macro | Brier | ECE | Paraphrase | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Glitter W4A4 All4 (run 1)** | 90.91% (210/231) | 92.49% | 0.11905 | **0.02685** | 36/36 | **107.6 ms** | **803.6 ms** |
| **Glitter W4A4 All4 (run 2)** | 90.91% (210/231) | 92.49% | 0.11905 | **0.02685** | 36/36 | **108.0 ms** | **805.8 ms** |
| **Glitter W4A4 All4 (run 3)** | 90.91% (210/231) | 92.49% | 0.11905 | **0.02685** | 36/36 | **107.1 ms** | **802.0 ms** |
| **Glitter W4A8 (`--precision w4a8`)** | **91.34% (211/231)** | **92.85%** | **0.11349** | 0.04155 | 36/36 | 145.2 ms | 1,236.8 ms |
| Atlas W4A4 (previous default) | 90.91% (210/231) | 92.50% | 0.1175 | 0.0289 | 36/36 | 146–148 ms | 1,050–1,060 ms |
| d3-ultra BF16 runtime (baseline) | 91.34% (211/231) | 92.90% | 0.1170 | 0.0330 | 36/36 | 633 ms | 3,070 ms |

All three W4A4 runs are 100% deterministic (identical accuracy, Brier, ECE, and
paraphrase agreement to the last decimal). Raw exports are in
`raw/jevbench-w4a4-run{1,2,3}.json` and `raw/jevbench-w4a8.json`.

## kev-suites (2,966 clean rows, fitted temperatures)

| Suite | `n` (clean) | Atlas W4A8 Acc | Atlas W4A4 Acc | **Glitter W4A4 All4 Acc** | **Glitter NLL / ECE** | Rejected / Truncated |
|---|---:|---:|---:|---:|---:|---:|
| `transfer-v4` | 656 | 87.0% | 87.7% | **87.80%** | **0.332 / 0.030** | 0 / 0 |
| `transfer-v9` | 1,046 | 83.6% | 83.7% | **84.42%** | **0.445 / 0.026** | 0 / 0 |
| `decision-v7` | 1,264 | 87.1% | 86.9% | **87.10%** | **0.343 / 0.013** | 0 / 0 |

Across all 2,966 clean rows, Glitter W4A4 All4 answers +10 more rows correctly
than Atlas W4A4 and +13 more than Atlas W4A8. Raw logs are in
`raw/kev-{transfer-v4,transfer-v9,decision-v7}.log`.

## 49-question BF16 Oracle (`oracle_check.py`)

| Build | `prefix_bidir` agree | `prefix_bidir` mean \|Δp\| | `prefix_bidir` mean KL | `causal` mean KL |
|---|---:|---:|---:|---:|
| **Glitter W4A4 All4 (default)** | 47/49 | **0.0234** | **0.01170** | 0.04228 |
| **Glitter W4A8 (`--precision w4a8`)** | **48/49** | **0.0180** | **0.00680** | 0.03561 |
| Atlas W4A4 (previous default) | 47/49 | — | 0.01475 | — |

Glitter W4A4 All4 cuts mean KL against d3's BF16 runtime by **20.7%** relative
to Atlas W4A4 while quantizing all projections (MLP + Attn + GDN.qkvz + GDN.out)
to NVFP4.

## Engine sweeps (`engine_sweep.py`, median of 5, W4A4 All4)

| `L` (prefix) | `N` (branches) | Total rows | Atlas W4A4 | **Glitter W4A4 All4** | Min | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 96 | 101 ms | **78.6 ms** | 78.5 ms | 1.28× |
| 256 | 1 | 288 | 139 ms | **104.1 ms** | 103.3 ms | 1.34× |
| 1,024 | 1 | 1,056 | 372 ms | **310.5 ms** | 310.3 ms | 1.20× |
| 2,048 | 2 | 2,112 | 788 ms | **583.5 ms** | 581.1 ms | 1.35× |
| 4,096 | 1 | 4,128 | 1,579 ms | **1,145.0 ms** | 1,142.0 ms | 1.38× |
| 1,300 | 1 | 1,332 | ~410 ms | **383.7 ms** | 381.2 ms | — |
| 1,300 | 12 | 1,728 | 520 ms | **439.7 ms** | 439.5 ms | 1.18× (`4.7 ms/q` incremental) |

## Concurrency & bit-exact merged-vs-solo invariance (`concurrency.py`)

Distinct 300-token prefixes × 4 branches × 40 tokens (460 rows per request):

| `K` | Atlas W4A4 all done | **Glitter wall p50** | **Glitter all done** | Merged per pass | `max \|Δp\| vs solo` |
|---:|---:|---:|---:|---:|---:|
| 1 | 202 ms | **131.7 ms** | **132 ms** | 1 | `0.0000` |
| 2 | 397 ms | **244.2 ms** | **245 ms** | 2 | `0.0000` |
| 4 | 731 ms | **527.9 ms** | **529 ms** | 3 | `0.0000` |
| 8 | 1,523 ms | **1,053.5 ms** | **1,056 ms** | 7 | `0.0000` |
| 16 | 2,984 ms | **1,967.4 ms** | **1,972 ms** | 14 | `0.0000` |

## Knowledge packs (`g3g4.py`, `g4_speed.py`, `mixed_packs.py`, `g5_long.py`)

| Set / Pack size | Rules followed | Argmax vs BF16 | Mean KL vs BF16 | Atlas pack p50 | **Glitter in-state p50** | **Glitter pack p50** |
|---|---:|---:|---:|---:|---:|---:|
| `handbook` (1,179 pack tok) | **35/35** | **118/120** | **0.0079** (Atlas `0.0151`) | 164.9 ms | 374.2 ms | **110.5 ms** |
| `rules4` (140 pack tok) | **128/128** | 324/336 | **0.0194** (Atlas `0.0379`) | 163.0 ms | 128.9 ms | **106.9 ms** |
| Long handbook (3,272 pack tok) | **35/35** | 116/120 (vs in-state) | — | 155 ms | 949 ms | **118 ms** |
| Long handbook (12,051 pack tok) | **35/35** | 114/120 (vs in-state) | — | 191 ms | 4,021 ms | **151 ms** (`26.6×` vs in-state) |

- 8-in-flight merged pack requests (`g3g4.py`) and 8-in-flight alternating
  2-pack requests (`mixed_packs.py`): **`max |Δp| = 0.000000`**.

## Native ViT image scoring & UMA + NVMe pack store

Synthetic geometric test patterns (PNG/JPEG/WebP, 1 question and 5 questions,
median backend ms):

| Resolution | Input tokens (1q) | Atlas 1q / 5q | **Glitter 1q / 5q** | **Glitter held pack (1q)** |
|---|---:|---:|---:|---:|
| 224×224 | 171 | 132 / 192 ms | **98.6 / 125.9 ms** | **74.5 ms** |
| 512×384 | 299 | 185 / 261 ms | **127.1 / 159.7 ms** | **75.8 ms** |
| 1024×576 | 683 | 329 / 434 ms | **281.7 / 320.0 ms** | **76.3 ms** |
| 1280×720 | 987 | 478 / 576 ms | **428.5 / 495.6 ms** | **78.0 ms** |
| 1600×900 | 1,507 | 773 / 899 ms | **698.4 / 773.4 ms** | **78.5 ms** |

- **NVMe spillover tier (`--store-gb 0.06 --store-dir ... --store-disk-gb 1.0`):**
  49.9 MiB evicted 640×480 image packs spilled cleanly to NVMe and reloaded +
  scored in **98.1 ms** (`|Δp| = 0.000018`, `pack;desc=held`).
- **Tokenizer parity:** 22/22 exact token-count match vs HuggingFace
  `AutoTokenizer` + `d3_ultra.Renderer` on `tests/fixtures/smoke.jsonl`.

## Realtime demos & concurrent photo/video throughput (`bac9fd06`)

Measured on `spark03` (`d3-ultra-all4-vis`, calibrated temperatures, `--packs 8 --store-gb 14` for RAM and `--store-gb 1 --store-dir ...` with `POSIX_FADV_DONTNEED` for true cold-SSD NVMe):

| Demo / Workload | Atlas baseline | **Glitter W4A4 All4** | Speedup |
|---|---:|---:|---:|
| `inbox` (4q/ticket, ~602 tok) | 243.1 ms p50 | **158.3 ms p50** (25.0 dec/s) | **1.54×** |
| `guard` (4q/check, ~673 tok) | 262.2 ms p50 | **175.2 ms p50** (22.6 dec/s) | **1.50×** |
| `typing` (5q/update, ~550 tok) | 230.4 ms p50 | **153.1 ms p50** (32.4 dec/s) | **1.50×** |
| `claims` 1q / 12q (~1,291 tok) | 213.6 / 522.4 ms | **151.3 / 381.4 ms** | **1.41× / 1.37×** |
| `packs` 12K handbook in-req / pack | 5,533 / 174.4 ms | **4,091 / 149.8 ms** (32/32 rules) | **1.35× / 1.16×** |
| `hn.html` 16 posts plain / profile pack | 34 / 33 ms/q | **20.3 / 20.6 ms/q** (~49/s) | **1.67× / 1.60×** |
| `village.html` 16 agents plain / 10.5K charter | 65.5 / 78.5 ms/q | **43.6 / 56.7 ms/q** | **1.50× / 1.38×** |
| `camera.html` 640×360, 4q (`inflight=1 / 2`) | 3.2 / 4.3 fps | **6.44 / 6.55 fps** (154 ms lag) | **2.01× / 1.52×** |
| `watch.html` Tears of Steel 640×267, 10q/frame | 3.0–3.7 fps (~600 ms) | **4.58–4.62 fps** (**218 ms** lag) | **1.38×** |
| `photos.html` 120 COCO fresh (`remember=true / false`) | 6.0 img/s (20.1 s) | **7.72 / 7.95 img/s** (15.1–16.2 s) | **1.3×** |
| `firehose.html` 125–250 COCO RAM re-sort | 33–37 img/s (4.4 s) | **58.3–60.4 img/s** (**2.1 s** / 4.3 s) | **1.68×** |
| `firehose.html` 125 COCO cold-SSD NVMe re-sort | 31.5–34 img/s | **52.4 img/s** (**2.38 s**, `max \|Δp\|=0.0`) | **1.60×** |
