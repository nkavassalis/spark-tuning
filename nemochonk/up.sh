#!/usr/bin/env bash
# up.sh: switch the cluster to Mistral 5 Nano at TP=2 across both Sparks. Stops every other model (stop_other_models), drops
# the page cache, starts the recipe's server (scripts/start.sh, unmodified) on the head as rank 0, then on the worker as a
# headless rank 1, and waits for the API. The multi-node flags go to `vllm serve` as start.sh's extra arguments.
#   nemochonk/up.sh                    # TP=2, VARIANT=S2, MTP 2 drafts over the pruned 32K draft vocabulary (2026-12-19), 1M context
#   DRAFT_VOCAB= nemochonk/up.sh       # full 262,144-token draft head (DRAFT_VOCAB=<list.json> picks another list; patch_draft_vocab.py)
#   INDEXER_HEADS= nemochonk/up.sh     # indexer scoring on DeepGEMM over 32 padded heads (default since 2026-12-19: Triton over the 4 real ones)
#   PROFILE=1 nemochonk/up.sh          # + vLLM's torch profiler on both nodes (POST /start_profile, /stop_profile; traces in ~/nemochonk/prof)
#   EP=1 nemochonk/up.sh               # TP=2 + --enable-expert-parallel (the fork has not validated EP; measured here)
#   VARIANT=stock nemochonk/up.sh      # same weights, FP8 trunk on FlashInfer CUTLASS (S2 runs it on b12x: +13-14% decode, NEMOCHONK.md)
# Knobs (env): VARIANT (stock|S2; the recipe's re-quantizing variants are refused), EP (0), MTP (1), MTP_TOKENS (2; 2026-12-19 sweep, NEMOCHONK.md), DRAFT_VOCAB (the 32K list), INDEXER_HEADS (4) / INDEXER_CHECK (unset),
#   MAXLEN (1048576), MAXSEQS (16), MAXBATCHED (8192), GMU (0.75), all passed to the recipe's start.sh.
# If API_KEY is set (cluster.env), the head serves with --api-key (benchmark lock-out). LIVE=1 serves without it.
# While waiting for the API, the server is stopped if a node's MemAvailable falls below 2 GiB (the overcommit that hung the
# head once, QWEN.md).
set -euo pipefail
. "$(dirname "$0")/lib.sh"
VARIANT=${VARIANT:-S2}; EP=${EP:-0}; LIVE=${LIVE:-0}
case $VARIANT in stock|S2) ;; *) echo "VARIANT=$VARIANT re-quantizes the weights; only stock or S2 (lib.sh)"; exit 1 ;; esac
KNOBS="VARIANT=$VARIANT MTP=${MTP:-1} MTP_TOKENS=${MTP_TOKENS:-2} MAXLEN=${MAXLEN:-1048576} MAXSEQS=${MAXSEQS:-16} MAXBATCHED=${MAXBATCHED:-8192} GMU=${GMU:-0.75} PORT=$PORT"
EPARG=""; [ "$EP" = 1 ] && EPARG="--enable-expert-parallel"
# Keep final request usage/cache details across recipe-managed launches.
METRICS_ARG="--enable-prompt-tokens-details --enable-per-request-metrics"
# Dotted keys, not JSON: start.sh re-splits its arguments through bash -c, which would strip JSON's quotes.
INDEXER_HEADS=${INDEXER_HEADS-4}   # unset = 4 (Mistral 5 Nano's real indexer heads, 2026-12-19); set but empty = DeepGEMM over 32 padded
DRAFT_VOCAB=${DRAFT_VOCAB-$ROOT/results/nemochonk/draft-vocab-32k.json}   # unset = the 32K list; set but empty = full head
[ -z "${DRAFT_VOCAB:-}" ] || [ -f "$DRAFT_VOCAB" ] || { echo "DRAFT_VOCAB=$DRAFT_VOCAB: no such file"; exit 1; }
PROFARG=""; [ "${PROFILE:-0}" = 1 ] && PROFARG="--profiler-config.profiler torch --profiler-config.torch_profiler_dir /work/prof \
  --profiler-config.torch_profiler_with_stack false --profiler-config.warmup_iterations ${PROF_WARMUP:-10} \
  --profiler-config.active_iterations ${PROF_ACTIVE:-30}"
[ "$LIVE" = 1 ] && API_KEY=""

. "$ROOT/scripts/models.sh"
stop_other_models "$CNAME"   # never two models in memory at once
for n in "$HEAD" "$WORKER"; do
  on "$n" "[ -x ~/$NEMO_HOME/venv/bin/vllm ]" || { echo "no recipe install on $n; run nemochonk/setup_nodes.sh"; exit 1; }
  make_container "$n"   # fresh container each start, so env changes in lib.sh apply
  if [ -n "${DRAFT_VOCAB:-}" ]; then   # pruned draft head: the token list on the node, the fork patched (idempotent)
    on "$n" "mkdir -p ~/$NEMO_HOME/draft_vocab && cat > ~/$NEMO_HOME/draft_vocab/$(basename "$DRAFT_VOCAB")" < "$DRAFT_VOCAB"
    on "$n" "docker exec -i $CNAME python3 -" < "$ROOT/nemochonk/patch_draft_vocab.py"
  fi
  if [ -n "${INDEXER_HEADS:-}" ]; then   # small-head indexer scoring (patch_indexer_heads.py; a no-op without the env var)
    on "$n" "docker exec -i $CNAME python3 -" < "$ROOT/nemochonk/patch_indexer_heads.py"
  fi
done
for n in "$WORKER" "$HEAD"; do drop_caches "$n"; done

head_ip=$(link_ip "$HEAD")
MN="--tensor-parallel-size 2 --nnodes 2 --master-addr $head_ip --master-port $MASTER_PORT $EPARG $PROFARG $METRICS_ARG"
KEYARG=""; [ -n "${API_KEY:-}" ] && KEYARG="--api-key $API_KEY"
echo "== head (rank 0): $KNOBS EP=$EP"
on "$HEAD" "cd $RECIPE_DIR && $(recipe_env) $KNOBS WAIT=0 ./scripts/start.sh $MN --node-rank 0 $KEYARG" < /dev/null
for i in $(seq 1 60); do on "$HEAD" "timeout 1 bash -c '</dev/tcp/$head_ip/$MASTER_PORT'" 2>/dev/null && break; sleep 5; done
echo "== worker (rank 1, headless)"
on "$WORKER" "cd $RECIPE_DIR && $(recipe_env) $KNOBS WAIT=0 ./scripts/start.sh $MN --node-rank 1 --headless" < /dev/null

echo "== waiting for the API (log on each node: ~/$NEMO_HOME/logs/serve_latest.log)"
AUTH=""; [ -n "${API_KEY:-}" ] && AUTH="-H 'Authorization: Bearer $API_KEY'"
t0=$(date +%s)
for i in $(seq 1 180); do
  if on "$HEAD" "curl -sf -m 5 $AUTH localhost:$PORT/v1/models" 2>/dev/null | grep -q "$SERVED_NAME"; then
    echo "ready after $(( $(date +%s) - t0 )) s"; break; fi
  for n in "$HEAD" "$WORKER"; do
    avail=$(on "$n" "awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo")
    if [ "$avail" -lt 2 ]; then
      echo "MemAvailable ${avail} GiB on $n: stopping"; "$ROOT/nemochonk/down.sh"; exit 1; fi
    if on "$n" "grep -qE 'EngineCore failed|Traceback' ~/$NEMO_HOME/logs/serve_latest.log 2>/dev/null"; then
      echo "failed on $n:"; on "$n" "tail -40 ~/$NEMO_HOME/logs/serve_latest.log"; "$ROOT/nemochonk/down.sh"; exit 1; fi
  done
  sleep 10
done
[ "$i" = 180 ] && { echo "not ready after 30 min"; exit 1; }
for n in "$HEAD" "$WORKER"; do
  on "$n" "grep -E 'GPU KV cache size|Maximum concurrency|Model loading took' ~/$NEMO_HOME/logs/serve_latest.log | tail -3"
  on "$n" "free -g | awk '/Mem:/{print \"$n mem used/avail GiB:\", \$3, \$7}'"
done
