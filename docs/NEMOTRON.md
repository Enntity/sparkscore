<!-- SPDX-License-Identifier: Apache-2.0 -->
# Nemotron 3.5 Decision 8B

Experimental text support for the [NVIDIA mixed NVFP4/FP8 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535).
GPU qualification is pending. D3-Ultra remains the default.

```bash
./start.sh --model nemotron
./start.sh --model nemotron --layout throughput
```

Each command replaces the current SparkScore container. The first start needs
about 14 GB for weights and the cached pack, plus the image and build space.
The installer checks the pinned files against
`install/nemotron-decision-8b-nvfp4.sha256`. NVIDIA distributes the weights under
OpenMDW-1.1. The downloaded LICENSE and NOTICE describe upstream terms.

Use `sparkscore-nemotron`, `sparkscore-latest` or `jev-latest` on
`/v1/systemone`. The served model ID is `sparkscore-nemotron`.
The API takes text and structured JSON for choice, noul and score questions.
Images require D3-Ultra. Named documents are included in the state on
each request. String states use a blank line between the document and ticket.
There is no persistent KV cache for this model.

## Layouts

* **accuracy** follows NVIDIA's `state_sees_own_question`. Each question and
  the state attend bidirectionally to one another. Independent reads share
  matrix multiplies, with separate attention ranges and positions.
* **throughput** follows `state_sees_no_questions`. The state sees only
  itself. Every question sees that state and its own full suffix. Its first
  position is the state length. This reduces work for multiple questions
  about one state and can change decisions, even for a single question.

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
checks that fused projection scales agree and retains the original formats.
The execution path uses cuBLASLt, fused residual normalization and quantization,
128-dimensional grouped-query attention, YaRN rotary embeddings, and a
candidate-only readout. `SPARKSCORE_NEMOTRON_PROFILE=1` inside the container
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
calibration. A cached D3 handbook and a recomputed Nemotron document have
different semantics, so report the inline case separately.
