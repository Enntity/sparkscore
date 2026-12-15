<!-- SPDX-License-Identifier: Apache-2.0 -->
# Nemotron reference for SparkScore

The independent reference run used NVIDIA's [BF16 checkpoint and inference code](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16/tree/23d5cfcfa6df559b92b1d4be81c7d980055f829e)
with Transformers 5.23.0, PyTorch 2.15.0, SDPA on Apple Metal and unit
temperatures. It supplies target probabilities for the CUDA implementation.
This receipt contains no Spark timings or CUDA model scores.

One offline run per layout of `NemotronForDecision.prepare_decisions` followed
by `decide` and FP32 softmax. The input and option probabilities for all 58
questions per layout are in [the raw file](raw/oracle-mps.jsonl). Candidate
order is false then true for noul, insertion order for choice and ascending
index for score. The 22 `smoke-N` requests follow `tests/fixtures/smoke.jsonl`
in zero-based order. Top-option matches against their 30 labeled decisions
were 30/30 for `state_sees_own_question` and 29/30 for
`state_sees_no_questions`. The latter missed `date/overdue_mar_20`.
The remaining 28 questions are from the installer and four demo cases.
This small check cannot establish general accuracy.

The renderer matched NVIDIA's preparation for both layouts on the installer,
22 smoke requests and 102 demo requests, with the handbook supplied as text
for named documents. The pack round trip recovered all 99 FP8 and 139 NVFP4
projection matrices, associated scales and 256 selected head rows from
[NVIDIA's NVFP4 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535).
