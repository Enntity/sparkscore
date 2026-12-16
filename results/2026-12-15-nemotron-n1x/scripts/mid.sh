#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
source setup
for pack in all4 nem; do
  for i in 1 2; do
    order="main trial"
    if test "$i" = 2; then order="trial main"; fi
    for v in $order; do
      export GLITTER_SPARKLE_PATH="$PWD/plugin-out/sparkles"
      if test "$v" = trial; then export GLITTER_SPARKLE_PATH="$PWD/trial/build/sparkles"; fi
      python mid.py cache/$pack >logs/mid_${pack}_${v}_${i}.jsonl
    done
  done
done
