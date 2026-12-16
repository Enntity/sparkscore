#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SparkScore on one DGX Spark: typed, calibrated decisions from d3-ultra 27B
# NVFP4, served natively by Glitter (C++20/CUDA SM121).
#
#   ./start.sh                 prepare whatever is missing (image, weights), serve, then smoke-test
#   ./start.sh --precision w4a8   the same, with W4A8 instead of the W4A4 default
#   ./start.sh --model nemotron [--layout accuracy|throughput] [--precision w4a4|mixed]   NVIDIA Decision 8B
#   ./start.sh build           pull the published image, or build it if it isn't published
#   ./start.sh convert         download the published NVFP4 weights (22 GB), checked by checksum
#   ./start.sh stop | status | logs
#   ./start.sh smoke           send one typed request and check the answer
#
# FROM_SOURCE=1 builds the image (Glitter at install/glitter-source.json, ~30 s)
# and converts d3-ultra yourself (about 96 GB of disk) instead.
#
# Settings (environment or .env): MODEL_ROOT (default ~/models/sparkscore),
# PORT (8015), BIND (127.0.0.1; 0.0.0.0 to serve your network), IMAGE (a
# specific image), SPARKSCORE_API_KEY (bearer key), KNOWLEDGE_DIR (a folder of
# *.md / *.txt documents, usable by name as knowledge_name, their packs built at
# startup), PACKS (knowledge packs held, 8 for D3, 1 for Nemotron, 0 turns them off), STORE_GB
# (UMA RAM budget for the pack store, e.g. 20: every image pack is kept, so a
# photo asked a new question skips its encoding), STORE_DIR and STORE_DISK_GB
# (a directory on NVMe and its budget, e.g. 300: evicted packs spill there and
# reload cleanly on demand).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
MODEL_ROOT=${MODEL_ROOT:-$HOME/models/sparkscore}
PORT=${PORT:-8015}
BIND=${BIND:-127.0.0.1}
NAME=sparkscore
PRECISION=${PRECISION:-}
MODEL=${SPARKSCORE_MODEL:-d3-ultra}
LAYOUT=${SPARKSCORE_LAYOUT:-accuracy}
while [[ ${1:-} == --* ]]; do
  case $1 in
    --model) MODEL=${2:?--model needs d3-ultra or nemotron} ;;
    --layout) LAYOUT=${2:?--layout needs accuracy or throughput} ;;
    --precision) PRECISION=${2:?--precision needs w4a4, w4a8 or mixed} ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift 2
done
case $MODEL in
  d3-ultra)
    [[ -z $PRECISION || $PRECISION == w4a4 || $PRECISION == w4a8 ]] || { echo 'invalid D3 precision' >&2; exit 2; }
    [[ $LAYOUT == accuracy ]] || { echo '--layout throughput requires Nemotron' >&2; exit 2; }
    model=$MODEL_ROOT/d3-ultra-NVFP4
    checkpoint=d3-ultra-nvfp4
    pack_key=$checkpoint-${PRECISION:-w4a4}
    model_id=sparkscore-d3 ;;
  nemotron)
    [[ $LAYOUT == accuracy || $LAYOUT == throughput ]] || { echo 'invalid Nemotron layout' >&2; exit 2; }
    [[ -z $PRECISION || $PRECISION == w4a4 || $PRECISION == mixed ]] || { echo 'Nemotron takes --precision w4a4|mixed' >&2; exit 2; }
    if [[ -z $PRECISION ]]; then
      if [[ $LAYOUT == throughput ]]; then PRECISION=mixed; else PRECISION=w4a4; fi
    fi
    [[ ${PACKS:-1} == 0 || ${PACKS:-1} == 1 ]] || { echo 'Nemotron takes PACKS=0 or 1' >&2; exit 2; }
    [[ -z ${STORE_DIR:-} && ${STORE_GB:-0} == 0 ]] || { echo 'Remove D3 store settings for Nemotron' >&2; exit 2; }
    checkpoint=nemotron-decision-8b-nvfp4
    model=$MODEL_ROOT/$checkpoint
    pack_key=$checkpoint-$PRECISION
    model_id=sparkscore-nemotron ;;
  *) echo '--model needs d3-ultra or nemotron' >&2; exit 2 ;;
esac
say() { printf '\033[1m== %s\033[0m\n' "$*"; }
image() { echo "${IMAGE:-$(install/build.sh --tag)}"; }
packs_cache=$MODEL_ROOT/.glitter-packs

build() {
  has_image && return
  if [[ ${FROM_SOURCE:-0} != 1 && -z ${IMAGE:-} ]] && docker pull "$(image)"; then return; fi
  say "building $(image) (Glitter C++20/CUDA SM121 from source: ~30 seconds)"; install/build.sh
}
has_image() { docker image inspect "$(image)" >/dev/null 2>&1; }
convert() {
  [[ -f $model/.converted ]] && return
  if [[ $MODEL == nemotron ]]; then
    install/fetch.sh "$MODEL_ROOT" "$checkpoint"
  elif [[ ${FROM_SOURCE:-0} == 1 ]]; then say "converting d3-ultra to NVFP4 in $MODEL_ROOT"; install/convert.sh "$MODEL_ROOT"
  else say "downloading the NVFP4 weights to $MODEL_ROOT"; install/fetch.sh "$MODEL_ROOT"; fi
}
smoke() { python3 install/smoke.py "http://127.0.0.1:$PORT" "$model_id"; }

serve() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  mkdir -p "$packs_cache"
  say "serving $(image) on $BIND:$PORT${PRECISION:+ ($PRECISION)}"
  docker run -d --name "$NAME" --gpus all --ipc=host --restart unless-stopped \
    -e SPARKSCORE_CHECKPOINT="$checkpoint" -e SPARKSCORE_LAYOUT="$LAYOUT" \
    -p "$BIND:$PORT:8015" \
    -v "$model:/model:ro" \
    -v "$packs_cache:/packs" \
    ${SPARKSCORE_API_KEY:+-e SPARKSCORE_API_KEY} ${PRECISION:+-e SPARKSCORE_PRECISION=$PRECISION} \
    ${PACKS:+-e SPARKSCORE_PACKS=$PACKS} ${KNOWLEDGE_DIR:+-v "$(cd "$KNOWLEDGE_DIR" && pwd):/knowledge:ro"} \
    ${STORE_GB:+-e SPARKSCORE_STORE_GB=$STORE_GB} \
    ${STORE_DIR:+-v "$(mkdir -p "$STORE_DIR" && cd "$STORE_DIR" && pwd):/store" -e SPARKSCORE_STORE_DISK_GB=${STORE_DISK_GB:-100}} \
    "$(image)" >/dev/null
  if [[ -f "$packs_cache/$pack_key/.packed" ]]; then
    say "loading $model_id"
  else
    say "packing .glit bundle for $model_id in $packs_cache"
  fi
  for _ in $(seq 1 600); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { say "ready: http://$BIND:$PORT/v1/systemone"; return 0; }
    [[ $(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null) == true ]] || { docker logs --tail 40 "$NAME" >&2; echo 'the server exited' >&2; exit 1; }
    sleep 1
  done
  docker logs --tail 40 "$NAME" >&2; echo 'not ready after 10 minutes' >&2; exit 1
}

case ${1:-up} in
  up) build; convert; serve; smoke ;;
  build) build ;;
  convert) convert ;;
  serve) serve ;;
  smoke) model_id=sparkscore-latest; smoke ;;
  stop) docker rm -f "$NAME" >/dev/null 2>&1 && say stopped || true ;;
  status) docker ps -a --filter "name=^$NAME\$" --format '{{.Names}}  {{.Status}}  {{.Image}}'
          docker exec "$NAME" python3 -c 'import json; m=json.load(open("/opt/sparkscore/glitter-source.json")); print("engine:", m["repository"], m["branch"], m["commit"])' 2>/dev/null || true
          docker exec "$NAME" sh -c 'if [ "$SPARKSCORE_CHECKPOINT" = nemotron-decision-8b-nvfp4 ]; then echo "Nemotron ${SPARKSCORE_PRECISION:-mixed} $SPARKSCORE_LAYOUT"; else echo "D3 ${SPARKSCORE_PRECISION:-w4a4}"; fi' 2>/dev/null || true
          curl -sf "http://127.0.0.1:$PORT/v1/limits" && echo ;;
  logs) docker logs -f --tail 100 "$NAME" ;;
  *) sed -n '2,25p' "$0" >&2; exit 2 ;;
esac
