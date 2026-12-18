# Shared by every <model>/up.sh: the cluster holds one model at a time. Sourced after the model's lib.sh (needs on, HEAD,
# WORKER, REPO). Two models in unified memory at once is the overcommit that hung the head once (QWEN.md), so this lives in
# one place instead of a hand-written stop list per up.sh (glm/up.sh and fp4local/up.sh each missed a model, 2026-10-24).
# Adding a model: put its container name(s) here; scripts/check_repo.py fails until you do.
MODEL_CONTAINERS="vllm_fp4local vllm_glmfp4 vllm_glm vllm_mimo mimo-toolcap dsv41-1017-exl3-tf vllm_flint_nvfp4 vllm_flint_bf16 nemochonk"   # config C (vllm-fn) is stopped via its repo

# stop_other_models <container to keep>...: stop config C and every other model container on both nodes, then refuse to go on
# if anything else is still running (an unknown model must not end up sharing memory with this one). Several names only
# for single-node models placed on different nodes (flint/: one Flint variant per Spark, never two on one).
# STOP_NODES (default "$HEAD $WORKER"): the nodes whose containers are stopped and checked. A single-node model that leaves
# the other node free for something else sets STOP_NODES=$HEAD (fp4local/up.sh TP=1). Config C and DeepSeek are TP=2 across both
# nodes, so they are stopped on both whenever the head is taken: one rank alone holds memory and serves nothing.
stop_other_models() {
  local keep=" $* " n c running
  kept() { [[ "$keep" == *" $1 "* ]]; }
  if ! kept vllm-fn && on "$HEAD" "docker ps -q -f name=^vllm-fn\$" | grep -q .; then
    echo "== stopping Qwen config C (vllm-fn)"; on "$HEAD" "cd $REPO && ./stop.sh"
  fi
  # DeepSeek (deepseek/): the recipe's stop.sh stops both ranks and its memguard watchdogs and saves the logs; a bare
  # docker rm would leave the watchdogs running.
  if ! kept dsv41-1017-exl3-tf && on "$HEAD" "docker ps -aq -f name=^dsv41-1017-exl3-tf\$" | grep -q .; then
    echo "== stopping DeepSeek (dsv41-recipe/stop.sh)"; on "$HEAD" "cd dsv41-recipe && ./stop.sh < /dev/null"
  fi
  for n in ${STOP_NODES:-$HEAD $WORKER}; do
    running=$(on "$n" "docker ps --format '{{.Names}}'")
    for c in $MODEL_CONTAINERS; do
      kept "$c" && continue
      if grep -qx "$c" <<<"$running"; then echo "== stopping $c on $n"; on "$n" "docker rm -f $c >/dev/null"; fi
    done
    # The quality harness (quality/*.sh, image spark-quality:*) runs on the worker and holds no model: let it be
    # (2026-10-24: a harness container for another server made mimo/up.sh refuse after config C was already stopped).
    running=$(on "$n" "docker ps --format '{{.Names}} {{.Image}}'" | awk '$2 !~ /^spark-quality:/ {print $1}' |
      while read -r c; do kept "$c" || echo "$c"; done)
    if [ -n "$running" ]; then echo "refusing: other containers still running on $n:"; echo "$running"; exit 1; fi
  done
}
