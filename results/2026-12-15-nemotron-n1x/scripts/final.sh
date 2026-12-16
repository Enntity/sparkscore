#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
source setup
export GLITTER_SPARKLE_PATH=$PWD/plugin-out/sparkles
for prec in nem all4; do
    SPARKSCORE_NEMOTRON_PROFILE=1 python sweep.py cache/$prec >logs/prof_$prec.jsonl 2>logs/prof_$prec.csv
    python analyze_stages.py < logs/prof_$prec.csv >logs/stages_$prec.jsonl
    python sweep.py cache/$prec >logs/sweep_$prec.jsonl
done
