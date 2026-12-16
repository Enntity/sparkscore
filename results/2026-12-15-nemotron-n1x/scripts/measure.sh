#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
source setup
export GLITTER_SPARKLE_PATH=$PWD/plugin-out/sparkles
tag=$1
shift
test ! -e logs/$tag.power
nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,power.draw,power.draw.instant,clocks.sm,temperature.gpu,pstate --format=csv,noheader,nounits -lms 500 >logs/$tag.power &
mon=$!
trap 'kill "$mon" 2>/dev/null || :; wait "$mon" || :' EXIT
"$@"
