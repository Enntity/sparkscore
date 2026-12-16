#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
source setup
export PACKS=1
bash measure.sh matchD python job.py d3 matchD install smoke demo packs feed jev1
bash measure.sh matchT python job.py throughput matchT install smoke ref check demo packs feed jev1
PACK=cache/all4 bash measure.sh matchA4 python job.py accuracy matchA4 install smoke ref check packs short jev1
bash measure.sh isolateT python job.py throughput isolateT isolate
PACK=cache/all4 bash measure.sh isolateA python job.py accuracy isolateA isolate
