#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
source setup
run(){
  local name=$1 kind=$2 precision=$3
  shift 3
  PACK=cache/$precision bash measure.sh "$name" python job.py "$kind" "$name" install original smoke "$@" demo extra jev1
}
run perfD d3 d3pack named
run perfT throughput nem ref check
run perfA4 accuracy all4 ref check
run perfT4 throughput all4 ref check
run perfA accuracy nem ref check
