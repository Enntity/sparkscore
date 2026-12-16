#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
source setup
for i in 1 2; do
   order="old tuned"
   if test "$i" = 2; then order="tuned old"; fi
   for variant in $order; do
     export GLITTER_SPARKLE_PATH=$PWD/plugin-out/sparkles
     if test "$variant" = old; then export GLITTER_SPARKLE_PATH=$PWD/sdk/lib/glitter/sparkles; fi
     python sweep.py cache/nem > "logs/${variant}${i}.jsonl"
   done
done
