#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
source setup
tag=$1
test ! -e logs/$tag.gemm
exec 9>.bench-lock
flock 9
nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,power.draw,power.draw.instant,clocks.sm,temperature.gpu,pstate --format=csv,noheader,nounits -lms 250 >logs/$tag.power &
mon=$!
trap 'kill "$mon" 2>/dev/null || :; wait "$mon" || :' EXIT
./${3:-matmul} "${2:-18}" >logs/$tag.gemm
tail -3 logs/$tag.gemm
tail -3 logs/$tag.power
