<!-- SPDX-License-Identifier: Apache-2.0 -->
# Nemotron 3.5 Decision 8B

Experimental text support for the [NVIDIA mixed NVFP4/FP8 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535).
The CUDA plugin was tested on an RTX Spark N1X with 48 SMs. See the
[paired N1X measurements](../results/2026-12-15-nemotron-n1x/RESULT.md)
for quality, latency, power, and limits. D3-Ultra remains the default model.
These numbers apply to the native plugin on N1X. A DGX Spark run with
this checkpoint and an end-to-end container test are still outstanding.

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

`tools/sparkscore/nemotron.py` uses the existing HTTP harness and the pinned
tokenizer and decision template. One in-process call per read enters the
SparkScore CUDA plugin. No Torch or Transformers model runs in the server.
The scheduler batches waiting requests with compatible prefixes. The packer
checks that fused projection scales agree. Mixed packs retain the original
formats. W4A4 packs keep the existing FP4 projections and convert the FP8 ones
to block-scaled E2M1 with E4M3 scales. This is a SparkScore conversion. The
checkpoint files stay unchanged.
The execution path uses cuBLASLt, fused residual normalization and quantization,
128-dimensional grouped-query attention, YaRN rotary embeddings, and a
candidate-only readout. Five row ranges have separately timed cuBLASLt
algorithms with split K disabled. In the last block only attention tiles
containing decision masks run. Only mask rows enter the final output
projection and MLP, with padding for the tensor cores. `SPARKSCORE_NEMOTRON_PROFILE=1` inside the container
adds per-stage CUDA event measurements to stderr. Leave it unset for timing.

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
