#!/usr/bin/env bash
# sweep_mtp.sh: decode speed of Mistral 5 Nano at TP=2 for several MTP draft lengths. For each value it relaunches the
# cluster with nemochonk/up.sh (API key on: needs API_KEY in cluster.env), checks nothing else is running, and runs
# scripts/bench_decode.py on the NEMOCHONK.md cells (code / code_ts / edit at 1K and 128K characters, 500 tokens, median of
# REPEATS) at T=0 and T=0.6, effort high. Results: results/nemochonk/nemochonk-tp2-<variant>-mtp<K>-sweep-<date>.json.
#   nemochonk/sweep_mtp.sh                 # KS="2 3 4 1"
#   KS="5" REPEATS=5 nemochonk/sweep_mtp.sh
#   DRAFT_VOCAB= TAG=fullhead nemochonk/sweep_mtp.sh   # up.sh knobs pass through (here: the full draft head); TAG names the files
# Leaves the cluster on the last K; relaunch with nemochonk/up.sh (default 2 drafts) afterwards.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); . "$ROOT/nemochonk/lib.sh"
: "${API:?API not set (cluster.env)}"; : "${API_KEY:?API_KEY must be set: the sweep runs locked}"; export API API_KEY
KS=${KS:-"2 3 4 1"}; REPEATS=${REPEATS:-3}; VARIANT=${VARIANT:-S2}; DATE=$(date +%F)
running() { curl -s -m 10 -H "Authorization: Bearer $API_KEY" "$API/metrics" | awk '/^vllm:num_requests_running/{s+=$2} END{print s+0}'; }
for K in $KS; do
  echo "=== MTP_TOKENS=$K: relaunch"
  LIVE=0 VARIANT=$VARIANT MTP_TOKENS=$K "$ROOT/nemochonk/up.sh" | tail -4
  [ "$(running)" = 0 ] || { echo "requests already running before the bench: not a clean run" >&2; exit 1; }
  out="$ROOT/results/nemochonk/nemochonk-tp2-$VARIANT-mtp$K${TAG:+-$TAG}-sweep-$DATE.json"
  "$ROOT/scripts/bench_decode.py" --url "$API" --model "$SERVED_NAME" --extra '{"reasoning_effort":"high"}' \
    --tasks code,code_ts,edit --contexts 1000,128000 --temps 0.0,0.6 --repeats "$REPEATS" \
    --label "tp2-$VARIANT-mtp$K${TAG:+-$TAG}-sweep" --json "$out"
  echo "requests running after the bench: $(running)"
  sed -i 's#http://[0-9.]*:#http://<head>:#' "$out"
done
