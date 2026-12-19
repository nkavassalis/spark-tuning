#!/usr/bin/env bash
# The Mistral 5 Nano quality suite, on the worker from ~/spark-quality (quality/ is the harness; same data and sandbox as every
# other model here).   ./nemochonk_suite.sh <api base, e.g. http://<head-link-ip>:8000> <key file> [label suffix]
# Mistral 5 always reasons: reasoning_effort (top level; chat_template_kwargs is rejected with HTTP 400) accepts low/high/max.
#   "thinking off" rows = effort low; thinking rows = effort high (the card's default).
# Sampling: the card's recommendation, temperature 1.0 / top_p 1.0 / min_p 0.005 (min_p rides in the *_KWARGS, top_k off).
#   Long context stays greedy (deep_eval.py), as for every model.
# Budget: 32768 tokens for every generated task (the 2026-10-24 standard for thinking runs; low effort uses a fraction of it).
# CONCURRENCY 8 (time to solve is run_tts.sh at C=1). Steps run in order of how much they tell apart; GSM8K last. Each is resumable.
# STEPS picks steps by number (default all: "1 2 3 4 5 6"), e.g. STEPS="1 2 3" for a partial rerun.
# Labels: NC-high<sfx> (HE+ / LCB80 thinking), NC-atc-high<sfx>, NC-low<sfx> (off rows + long context), TTS32-nc-high<sfx>.
set -uo pipefail
cd ~/spark-quality
export API="${1:?api}" API_KEY="$(cat "${2:?key file}")" MODEL=nemochonk-nano CONCURRENCY=${CONCURRENCY:-8}
S=${3:-}
export THINK_MAX_TOKENS=32768 THINK_TEMP=1.0 THINK_TOP_P=1.0 THINK_TOP_K= THINK_KWARGS='{"reasoning_effort":"high","min_p":0.005}'
export NOTHINK_KWARGS='{"reasoning_effort":"low","min_p":0.005}' NOTHINK_MAX_TOKENS=32768 NOTHINK_TEMP=1.0 NOTHINK_TOP_P=1.0
step() { case " ${STEPS:-1 2 3 4 5 6} " in *" $1 "*) echo "=== $(date -u +%FT%TZ) start $2"; return 0 ;; esac; return 1; }
step 1 "HE+ LCB80 (high)" &&   TASKS="humaneval lcb" ./run_deep.sh NC-high$S
step 2 "HE+ MBPP+ (low)" &&    TASKS="humaneval mbpp" ./run_quality.sh NC-low$S
step 3 "longctx (low)" &&      TASKS=longctx ./run_deep.sh NC-low$S
step 4 "atc147 (high)" &&      TASKS=lcb LCB_DATA=atc147.jsonl ./run_deep.sh NC-atc-high$S
step 5 "TTS (high)" &&         ./run_tts.sh TTS32-nc-high$S
step 6 "GSM8K (low)" &&        TASKS=gsm8k ./run_quality.sh NC-low$S
echo "=== $(date -u +%FT%TZ) suite done"
