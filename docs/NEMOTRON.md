<!-- SPDX-License-Identifier: Apache-2.0 -->
# Nemotron 3.5 Decision 8B

Text support for the [NVIDIA mixed NVFP4/FP8 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535),
served directly by the native C++20/CUDA server (`glitter serve-sparkscore`,
`1.04 s` median cold start, CUDA graphs, and bit-exact request coalescing up
to `105.1 req/s` at `K=16`). D3-Ultra remains the default model and handles
images.

On one idle NVIDIA DGX Spark (GB10, CUDA 13.5, 3 consecutive reps), `nem-w4a4`
in accuracy mode scores **212/231 (91.77%)** on public JevBench v1.6.1 at
**27.47 ms p50** (`205.1 ms` p95, Brier `0.126`, ECE `0.040`). In throughput
mode it scores 12-question insurance claims in **85.1 ms** (`7.1 ms/decision`)
and 12.8K-token cached handbooks in **48.1 ms** (`36/36` override rules). See
[results/2026-12-25-cuda135-fast/RESULT.md](../results/2026-12-25-cuda135-fast/RESULT.md)
for the DGX Spark measurements and
[results/2026-12-15-nemotron-n1x/RESULT.md](../results/2026-12-15-nemotron-n1x/RESULT.md)
for the earlier N1X laptop comparison.

```bash
# Accuracy with W4A4 projections
./start.sh --model nemotron

# Shared state with NVIDIA's original mixed projections
./start.sh --model nemotron --layout throughput

# Fastest multi-question replay, with lower public benchmark accuracy
./start.sh --model nemotron --layout throughput --precision w4a4

# NVIDIA's original layout and precision
./start.sh --model nemotron --precision mixed
```

Each command replaces the current SparkScore container. The first start needs
about 14 GB for weights and the cached pack, plus the image and build space.
Caching both precisions uses about 19 GB including the checkpoint.
The installer checks the pinned files against
`install/nemotron-decision-8b-nvfp4.sha256`. NVIDIA distributes the weights under
OpenMDW-1.1. The downloaded LICENSE and NOTICE describe upstream terms.

Use `sparkscore-nemotron`, `sparkscore-latest` or `jev-latest` on
`/v1/systemone`. The served model ID is `sparkscore-nemotron`.
The API takes text and structured JSON for choice, noul and score questions.
Images require D3-Ultra.

## Knowledge packs

Register a document with `PUT /v1/knowledge/NAME` and a JSON body containing
`{"text":"..."}`. Registration warms the pack. Pass `"knowledge_name":"NAME"`
alongside a string `state` and the usual questions on subsequent requests.
Inline `knowledge` text uses the same cache. Both layouts hold one document
on the GPU. The first pack allocates 4.25 GiB for keys and values. A different
document token sequence replaces the resident pack. Registered names stay
available and warm again on use.

The document attends bidirectionally within itself. Tickets and questions
can read the document. Encoding the document independently means it cannot
read each new ticket. On the 31-ticket handbook replay, throughput mode took
81.6 ms median warm, down from 2,899 ms for a full reread. Both paths matched
all 36 labeled overrides. Eight of 57 other top choices changed. Structured
states use a full reread. To force a full reread for all requests, launch
with `PACKS=0`.

## Layouts

* **accuracy** follows NVIDIA's `state_sees_own_question`. Each question and
  the state attend bidirectionally to one another. Independent reads share
  matrix multiplies, with separate attention ranges and positions.
* **throughput** follows `state_sees_no_questions`. The state sees only
  itself. Every question sees that state and its own full suffix. Its first
  position is the state length. This reduces work for multiple questions
  about one state and can change decisions, even for a single question.

## Picking a precision

Use **accuracy with W4A4** for single questions and for tickets where the
state needs to be interpreted separately for each question. On the 231 public
JevBench tasks this retained the mixed build's 211 correct decisions and
lowered median latency from 35.6 to 31.7 ms. The models do differ on
individual predictions. The mixed build stayed closer to the BF16 reference
probabilities.

Use **throughput with mixed precision** when one request asks several questions
about the same state. It scored 210/231 with 134 ms median for a 12-question
claim. For the lowest latency, **throughput with W4A4** reduced that to 118 ms
at 206/231 in the four-configuration comparison.

## Request limits

The API retains SparkScore's limits of 256 questions, 255 choice options,
10 score levels, 32,768 tokens per question including readout and 65,536
per request. Accuracy mode charges for the state for each question. The
engine splits reads above 32,768 rows or 1,024 candidates between questions.
The server uses unit temperature in both layouts.

## Implementation

`glitter serve-sparkscore` detects `nemotron.glit` automatically and serves
`/v1/systemone`, `/v1/models`, and `/v1/knowledge` directly in C++20/CUDA with
zero Python runtime overhead (`1.04 s` median cold start on DGX Spark). The
scheduler coalesces concurrent requests (`K=1..16`, `max |Δp| = 0.000000`) and
replays bucketed CUDA graphs for short passes. Dense MLP layers fuse
Gate+Up+SiLU into a single 17-warp TMA SM121 NVFP4 kernel with on-the-fly
FP4 requantization; prefill attention uses block-scaled FP8 Tensor Core tiles
with YaRN rotary embeddings and candidate-only readout. `tools/sparkscore/nemotron.py`
remains available for offline harness checks. `SPARKSCORE_NEMOTRON_PROFILE=1`
inside the container adds per-stage CUDA event measurements to stderr. Leave it
unset for timing.

## Paired demo replay

Generate the cases once from the web demo. Use a fresh output directory
for each model and layout. Run against an isolated test server because
the named-document scene registers the demo handbook.

```bash
node demo/requests.cjs > /tmp/demo.jsonl
python3 -m tools.sparkscore.bench.demos --cases /tmp/demo.jsonl \
    --model sparkscore-nemotron --out /tmp/nemotron-accuracy
```

Repeat for throughput and for `--model sparkscore-d3` after switching the
server. The harness records all repetitions, the warmup, endpoint metadata,
input digests, predictions and timing. It samples typing at edit boundaries.
The guard labels reflect the demo's allowed calls with simulated output.
The handbook checks its authored overrides. Other scenes support paired
latency and agreement comparisons. Use JevBench for labeled accuracy and
calibration. Report the warm named handbook separately from the case
that includes the full document directly in the state.
