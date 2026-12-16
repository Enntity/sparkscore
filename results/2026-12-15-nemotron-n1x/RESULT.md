<!-- SPDX-License-Identifier: Apache-2.0 -->
# SparkScore on N1X · D3-Ultra vs Nemotron Decision 8B

**Both models answered 210 of 231 public JevBench items correctly.**
Nemotron in throughput mode took **35.4 ms** at the median against
**108.0 ms** for D3-Ultra. The two models disagreed on which questions
they got right. Each corrected ten errors made by the other. D3 had lower
Brier error and better calibration. This is a tie on top-choice accuracy
for one dataset.

## Final comparison and video

Native CUDA sources at SparkScore `5652041db2a99fe4d0b5ad4dff0ae45d28608ff1`.
Same RTX Spark N1X laptop, sequential server runs, same inputs, no profiling
events during endpoint timing. Windows Best Performance and operator-selected
Lenovo Creator mode. Median sampled power across the runs was 62.5–62.7 W.
The source build ran directly in ARM64 WSL2. See [the implementation
guide](../../docs/NEMOTRON.md) for launch commands and limitations.

| Model and configuration | Correct | Median | p95 | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| D3-Ultra 27B W4A4 | 210/231 | 108.0 ms | 858.7 ms | .1190 | .0269 |
| Nemotron 8B throughput, mixed | 210/231 | 35.4 ms | 321.8 ms | .1467 | .0563 |
| Nemotron 8B accuracy, W4A4 | 211/231 | 31.7 ms | 283.1 ms | .1243 | .0408 |

The video shows the first two rows. It animates recorded results, with
the same start time and each side stopping when its work is done. For each
scene we sum the HTTP durations in run two of three. Each result appears
at its recorded completion time rounded to a video frame. No browser
animation time, arrival gaps or registration time is counted. Timing
includes HTTP, rendering, tokenization, inference and answer formatting.
All percentages, timings and ratios use the unrounded records.

| Demo | Work | D3 elapsed | Nemotron elapsed | Ratio | D3 / Nemotron pooled median per request |
|---|---|---:|---:|---:|---:|
| Inbox | 28 tickets | 5.285 s | 1.632 s | 3.24× | 188.3 / 58.1 ms |
| Tool guard | 15 calls | 3.205 s | 0.968 s | 3.31× | 213.6 / 64.0 ms |
| Reply review | 7 edits | 1.271 s | 0.404 s | 3.15× | 180.7 / 56.7 ms |
| Claims | 10 files × 12 questions | 3.957 s | 1.340 s | 2.95× | 390.9 / 133.8 ms |
| Hacker News | 18 batches × 16 headlines | 11.751 s | 5.148 s | 2.28× | 640.7 / 285.4 ms |
| Knowledge pack | 31 tickets | 4.752 s | 2.533 s | 1.88× | 153.3 / 81.6 ms |

Every repetition matched the 15 tool-guard decisions and 36 handbook
overrides for both models. Other outputs do not have full ground truth.
For instance, 233 of the 288 topic labels matched between the models. All
top choices were stable across repetitions for each model. [Frozen
headlines](raw/feed.jsonl) use the topic request in `demo/hn.html` with
titles from the public [Hacker News API](https://hn.algolia.com/api).
The video excludes the simulation and image scenes.

## Reusing a document

Each model registered the same 58,093-character handbook once. Registration
including warmup took 4.80 s for D3 and 2.93 s for Nemotron throughput.
D3 held 12,068 tokens. Nemotron held 12,811. Nemotron reuses a bidirectional
document's per-layer K/V and its tokenization. A new ticket can attend to the
document. Document tokens no longer attend to that ticket. This is a distinct
attention pattern from rereading everything together.

| Nemotron | Uncached median | Cached median | Overrides matched | Other top choices changed |
|---|---:|---:|---:|---:|
| Throughput mixed | 2,899 ms | 81.6 ms | 36/36 | 8 of 57 |
| Accuracy W4A4 | 7,327 ms | 102.4 ms | 36/36 | 3 of 57 |

The uncached columns use the earlier full reread implementation. The cached
medians use three final replays. Both layouts passed alternating, concurrent,
eviction and reload checks for two documents with opposing answers and
ordinary requests without documents.

## Prior qualification and precision choices

The following tables preserve the earlier four-configuration experiment.
They precede the reusable KV implementation and final 272–320 row tuning.
Use the final comparison above for the video.

### Setup

One Lenovo Pro 9 15N1X11, NVIDIA RTX Spark N1X, 48 SM, ARM64 WSL2, CUDA
13.4, driver 621.47. AC power with Windows Best Performance. The operator
selected Lenovo Creator mode. The exact switch time was not logged. The
comparison below uses the runs where median sampled power was
62–63 W for all five processes. Native Glitter core
`43fe78a8f1ee531b294a54052cee7b4da80f3b33`, SparkScore inference code
`857123a3f812cf5220a3ee3659f83fbd8ae0e416`. The harness ran from an archive,
so its Git checkout field for SparkScore is null. The launch defaults were
selected after measuring all four configurations. Each configuration below
was selected explicitly for measurement.

Use [the checkpoint manifest](../../install/checkpoints.json) for upstream
revisions. D3-Ultra ran its standard W4A4 configuration with calibrated
temperatures, eight GPU-accessible knowledge packs, 16,384 tokens, 128
branches and 16 concurrent slots. Nemotron used temperature 1 for every type.
Mixed retains NVIDIA's FP4/FP8 projections. W4A4 additionally quantizes
the FP8 projections in SparkScore. Accuracy reads the full state separately
for each question. Throughput computes one state with independent question
branches. All requests used loopback HTTP. These are independent measurements.
The image was not published or tested end to end.

### Public JevBench v1.6.1

The [harness at 609a664e](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5)
ran the typesafe adapter on all 231 easy, hard and original tasks once per
profile in the earlier comparison. Coverage was 100%. Dataset hash
`dc3995d8ae1e2fc8e81ce38431add509eb8bb39b85aadfd0c7c32079382dde51`
matches the [December DGX Spark run](../2026-12-01-glitter-engine/RESULT.md).
Lower Brier and ECE are better. Gains and losses count changed correctness
relative to D3 on the same items.

| Profile | Correct | Gains / losses | Brier | ECE | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| D3 W4A4 | 210 | — | .1190 | .0269 | 107.8 | 852.6 |
| Accuracy mixed | 211 | 9 / 8 | .1268 | .0506 | 35.6 | 327.9 |
| Accuracy W4A4 | 211 | 10 / 9 | .1243 | .0408 | 31.7 | 280.6 |
| Throughput mixed | 210 | 10 / 10 | .1467 | .0563 | 36.1 | 320.2 |
| Throughput W4A4 | 206 | 7 / 11 | .1641 | .0734 | 31.8 | 290.6 |

A one-item margin is weak evidence of a quality difference. All five
initial qualifying runs reproduced these correct counts. Only the
first D3 and throughput mixed qualifying runs were on Windows Balanced.
D3 then took 140.7 ms median, 1,216.5 ms p95. The earlier DGX system took
107.1–108.0 ms median and 802.0–805.8 ms p95 with a different Glitter
revision, OS and CUDA version. No Nemotron DGX measurements are implied.

### Early text demo replay

Median milliseconds per HTTP request pooled over three passes, one warmup
per suite. The named scene has one measured pass after document registration
and warmup. The [main cases](raw/demo.jsonl) came from
[the demo generator](../../demo/requests.cjs). [Additional cases](raw/extra.jsonl)
freeze the first 16 villagers from a seeded simulation under three events and
one batch of 16 Hacker News titles from the Algolia API under four labels.
The HN profile pack, interactive rendering, photos and video are outside this
replay. Nemotron serves text only.

| Scene | Requests per pass | D3 | Accuracy mixed | Accuracy W4A4 | Throughput mixed | Throughput W4A4 |
|---|---:|---:|---:|---:|---:|---:|
| Inbox | 28 | 189 | 105 | 91 | 58 | 50 |
| Tool guard | 15 | 215 | 109 | 95 | 65 | 56 |
| Typing edits | 7 | 183 | 108 | 95 | 58 | 50 |
| Claim, 1 question | 10 | 166 | 55 | 50 | 55 | 49 |
| Claim, 12 questions | 10 | 404 | 552 | 441 | 134 | 118 |
| Handbook inline | 1 | 4,438 | 8,487 | 7,302 | 2,894 | 2,472 |
| Village, 16 choices | 3 | 794 | 1,782 | 1,280 | 348 | 310 |
| Hacker News, 16 posts | 4 | 390 | 948 | 699 | 149 | 131 |
| Named handbook | 31 | 153 | — | 7,327 | 2,899 | — |

All five profiles matched the demo's 15 allow/block decisions and all
three inline handbook labels in every repetition. All three uncached or D3 named runs matched 36/36 rule labels.
The guard labels follow the demo's simulated tool outcomes. On the named
scene only the rule-specific questions are labeled. In these earlier runs Nemotron recomputed
the state including the document for each ticket. D3 reused the cached
document. The three-question inline case used 38,834 rendered tokens in
accuracy mode versus 13,116 in throughput mode. Accuracy required two GPU
passes.

All top choices were stable across the three replays. Agreement with D3
across the 452 decisions per pass was 382 (accuracy mixed), 383 (accuracy
W4A4), 377 (throughput mixed) and 379 (throughput W4A4). Agreement alone
does not measure quality. The village batch is a good example. Throughput
mixed matched 25 of 48 D3 choices. Its slowest village request took 796 ms,
including 790 ms in the backend. See [all repetitions](summary.json) for
tail latencies and scene-level counts.

## Numerical and API checks

The [BF16 reference](../2026-12-15-nemotron-reference/RESULT.md) provides
58 decisions per layout. Top choices and mean KL divergence were 56/58 and
.002316 for accuracy mixed, 57/58 and .007220 for accuracy W4A4, 57/58
and .000976 for throughput mixed and 57/58 and .007315 for throughput
W4A4. Lower KL means closer probabilities. Both accuracy builds answered
30/30 labeled smoke questions correctly. D3 and both throughput builds
answered 29/30.

The previous installer ticket described a 30-day refund policy and an
annual-plan pro-rata rule without specifying which took precedence after
five months. Both throughput profiles denied the refund. D3 and both
accuracy profiles approved it. The installer now explicitly distinguishes
monthly and annual rules. Every profile passed the clarified test. The
original prompt and results remain in the receipts.

All four Nemotron variants reproduced the same probabilities in the
solo, batched, repeated and eight-client concurrency checks.
A separate mixed precision boundary test exercised 256 branches, 1,024
candidates, split reads, ragged suffixes and a 32,768-token single sequence.
These are finiteness, normalization and isolation checks. The BF16 sample
does not establish long-context quality.

## Power and performance limits

The Windows Balanced setting held the initial 8,192-square BF16 loop
near 31 W. The same constant-input loop under Windows Best Performance
had a median 62.1 W and finished near 53 W. A subsequent random-input
BF16 run reached 84.4 W instantaneous and a median of 62.1 W. The later
dense FP4/FP8 loop reached 83.6 W instantaneous and a median 64.6 W. The
highest instantaneous sample in the campaign was 88.87 W during D3.
These samples measure the GPU. AC wall power was not measured. NVIDIA reported software
power capping during sustained matmuls. No firmware or clock overrides
were applied. WSL wall-clock stamps occasionally jumped, so the power
summaries use sample order. Request durations use monotonic clocks and
kernel timings use CUDA events.

Measured references on this GPU were 286.6 GB/s on a streaming read
and peaks of 329.3 dense FP4 and 161.3 FP8 TFLOP/s in repeated 8,192-square
cuBLASLt multiplies. [Stage estimates](roofline.txt) sum the larger of the
estimated memory and compute times of each projection. Matrix traffic counts
weights, activations, scales and output once per GEMM. The final pruned
operations are charged to other work. A 288-row mixed pass took 33.0 ms
without profiling. Its profiled projections used about 70% of the empirical
roof estimate. At 1,472 rows the projection ratio was 95%, with another
20.7 ms in attention. At 4,128 rows the mixed estimate exceeded 100%,
showing that square-kernel peaks at varying clocks are imperfect proxies.
The profiler and uninstrumented trials are separate. These estimates cannot establish saturation at every shape.

The first implementation reused one algorithm per projection shape. The
four-range build pruned the last block to decision rows, converted V once,
and used a simpler attention mask. We ordered sweeps old/new/new/old.
The 288-row mixed median averaged 49.4 ms for the first build and 35.4 ms
for the four-range build. A fifth group tuned on 288 rows improved this
range further. Using 192 as the tuning point for all smaller medium reads
slowed 240–256 rows, so the final build kept the 240 tuning point. One
W4A4 boundary trial had a large transient slowdown. The full records are
included. W4A4 throughput saves time on multi-question reads, but lost
four JevBench answers relative to throughput mixed, so it remains opt-in.

## Receipts and repeatability

* [Per-profile results and all repetitions](summary.json), [paired calls](paired.csv),
  [power and GEMM measurements](hardware.json), [raw archive](raw/measurements.tar.gz).
* Archive names `matchD`, `matchT`, `matchA4` correspond to the three final
  rows. The video uses `run-2.jsonl` from `demo`, `feed` and `packs`.
  `perfD`, `perfA`, `perfA4`, `perfT`, `perfT4` record earlier comparisons.
  `docT` and `docA4` reread the handbook. `cacheT`, `cacheA4` and
  `fastcache` are cache trials. `isolateT`, `isolateA` and `installed`
  record pack isolation. `base`, `base2`, `speed`, `qa`, `qt4`, `qa4` and
  `ref-*` are initial runs. `first`, `trial4` and `tuneA` are development probes.
  `initial/` preserves the earlier profiling sweep. A failed launch pointed
  at the wrong shared library path and overlapped another development
  check. Its partial results were discarded before any comparison.
* Home directory names in raw paths were replaced with `user`. Original
  nested checksum files have been omitted. The top-level checksum covers
  the exported archive. No weights are included.
* To reproduce the final runs, use a private ARM64 CUDA workspace. Put the
  checked-out SparkScore source at `src`, the pinned harness at `jevbench`,
  and the out-of-tree CMake plugin build at `plugin-out`. Copy the scripts,
  JSONL inputs and the [BF16 vectors](../2026-12-15-nemotron-reference/raw/oracle-mps.jsonl)
  to that workspace. Provide a `setup` file exporting the installed Glitter
  and Python environment paths and `PYTHONPATH=$PWD/src`. Pack D3 under
  `cache/d3pack` using `pack_sparkscore.py --all-fp4`. Use `pack_nemotron.py`
  to build `cache/nem` and add `--all-fp4` for `cache/all4`. Create `logs/`
  and run `bash compare.sh`. The driver binds loopback port 18516 and
  tears each server down on exit. It requires an idle GPU.
* To recompute the summaries without a GPU, from this directory run the
  following with Python 3.14.6.

```bash
work=$(mktemp -d)
tar xzf raw/measurements.tar.gz -C "$work"
python3 scripts/report.py "$work" | diff - summary.json
python3 scripts/hardware.py "$work" | diff - hardware.json
python3 scripts/roofline.py "$work" | diff - roofline.txt
python3 scripts/paired.py "$work" | diff - paired.csv
```
