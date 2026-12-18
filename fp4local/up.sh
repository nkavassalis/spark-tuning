#!/usr/bin/env bash
# up.sh: switch the cluster to nvidia/Qwen3.8-Flash-Next-FP4-Local at TP=2. Stops any other model (stop_other_models, scripts/models.sh),
# drops the page cache, starts the head, waits for its rendezvous port, starts the headless worker, waits for the API.
#   fp4local/up.sh
# The vLLM env and flags are nvidia's DGX Spark recipe from the model card, verbatim, except TP 1 -> 2 (+ multi-node
# and the NCCL/CX7 settings Qwen config C uses). That includes torch.compile (VLLM_USE_AOT_COMPILE + a fusion pass),
# which AGENTS.md otherwise forbids: approved by the user for this test on 2026-10-16, with Qwen stopped first.
# If API_KEY is set (cluster.env), the head serves with --api-key and every client must send it (benchmark lock-out).
# LIVE=1: production mode for agents. No API key (like config C), and served as `qwen3.8-flash-next` too, so pi's existing
#   `qwen` provider works unchanged.
# Knobs (env): SPEC_TOKENS (4), MAX_SEQS (8), MAX_BATCHED (4096), GMU (0.8; 0.84 with LIVE=1), PLE_MEMORY (disk; device with
#   LIVE=1), LIVE (0),
#   EP (0; 1 = --enable-expert-parallel, as config C runs).
#   PLE_MEMORY: disk (recipe; io_uring reads from NVMe), ram/shared (mapped host), device (table in GPU memory). This build's
#   VLLM_PLE_TABLE_MEMORY rejects "device", so device goes in as --additional-config '{"ple_table_memory":"device"}'.
# TP=1: the head alone (nvidia's validated single-Spark layout), leaving the worker free for other work. Only the head's
#   containers are stopped and checked; on the worker the one thing done is removing the TP=2 rank-1 vllm_fp4local container.
#   Defaults to nvidia's recipe (PLE on disk, GMU 0.8) even with LIVE=1: at TP=1 the whole 50.6 GiB PLE table would sit on one
#   node, ~27 GiB more than TP=2's share. Back to both nodes: run the TP=2 command again (it stops this first).
#   TP=1 LIVE=1 SPEC_TOKENS=2 fp4local/up.sh
# KEEP: space-separated names of non-model containers to leave running (e.g. an idle shell). They must hold no model memory.
# While waiting for the API, the container is removed if a node's MemAvailable falls below 2 GiB (the overcommit that hung the
# head once, QWEN.md).
set -euo pipefail
. "$(dirname "$0")/lib.sh"
SPEC_TOKENS=${SPEC_TOKENS:-4}; MAX_SEQS=${MAX_SEQS:-8}; MAX_BATCHED=${MAX_BATCHED:-4096}
LIVE=${LIVE:-0}; EP=${EP:-0}; TP=${TP:-2}; KEEP=${KEEP:-}
case $TP in 1) NODES=$HEAD; GMU=${GMU:-0.8}; PLE_MEMORY=${PLE_MEMORY:-disk} ;; 2) NODES="$HEAD $WORKER" ;;
  *) echo "TP must be 1 or 2"; exit 1 ;; esac
if [ "$LIVE" = 1 ]; then GMU=${GMU:-0.84}; PLE_MEMORY=${PLE_MEMORY:-device}   # live: PLE table in memory (FP4LOCAL.md, 2026-10-21)
else GMU=${GMU:-0.8}; PLE_MEMORY=${PLE_MEMORY:-disk}; fi                       # benchmark mode: nvidia's recipe
EPARG=""; [ "$EP" = 1 ] && EPARG="--enable-expert-parallel"
PLE_ENV="export VLLM_PLE_TABLE_MEMORY=\"$PLE_MEMORY\""; PLEARG=""
if [ "$PLE_MEMORY" = device ]; then PLE_ENV=""; PLEARG="--additional-config '{\"ple_table_memory\":\"device\"}'"; fi
NAMES=$SERVED_NAME
if [ "$LIVE" = 1 ]; then NAMES="qwen3.8-flash-next $SERVED_NAME"; API_KEY=""; fi

. "$ROOT/scripts/models.sh"
# never two models in memory at once; then nothing but this model, the quality harness and KEEP may run on NODES
STOP_NODES=$NODES stop_other_models "$CNAME" $KEEP
for n in "$HEAD" "$WORKER"; do on "$n" "docker rm -f $CNAME >/dev/null 2>&1 || true"; done   # TP=1: the worker's rank 1 too
for n in $NODES; do drop_caches "$n"; done

head_ip=$(link_ip "$HEAD")
snap=snapshots/$HF_REV
for n in $NODES; do
  on "$n" "[ -f ~/$HUB_DIR/$snap/config.json ]" || { echo "checkpoint missing on $n; run fp4local/setup_nodes.sh"; exit 1; }
done
on "$HEAD" "rm -f ~/$CACHE_NAME/api_key"
if [ -n "${API_KEY:-}" ]; then
  printf '%s' "$API_KEY" | on "$HEAD" "umask 077; cat > ~/$CACHE_NAME/api_key"
fi

serve_script() {   # serve_script <rank> <extra args>; nvidia's DGX Spark env, verbatim
  local par="--tensor-parallel-size 1 --pipeline-parallel-size 1"
  [ "$TP" = 2 ] && par="--tensor-parallel-size 2 --pipeline-parallel-size 1 --nnodes 2 --node-rank $1 --master-addr $head_ip --master-port $MASTER_PORT"
  cat <<EOS
set -e
$PLE_ENV
export B12X_DISK_BACKEND="io_uring"
export CUTE_DSL_ARCH="sm_121a"
export SAFETENSORS_FAST_GPU="1"
export VLLM_WORKER_MULTIPROC_METHOD="spawn"
export VLLM_SSM_CONV_STATE_LAYOUT="DS"
export VLLM_USE_AOT_COMPILE="1"
export VLLM_USE_MEGA_AOT_ARTIFACT="1"
export VLLM_USE_V2_MODEL_RUNNER="1"
export B12X_POLICY_MODE="auto"
export VLLM_MXFP8_LM_HEAD="1"
export VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE="w13"
export VLLM_B12X_MOE_FP4_FORCE_A16=1
export B12X_W4A16_A4_PREFILL=1
KEY=""; [ -s /root/.cache/api_key ] && KEY="--api-key \$(cat /root/.cache/api_key)"
exec vllm serve /root/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/$snap \\
  --served-model-name $NAMES \\
  $par \\
  --mamba-cache-mode align --enable-prefix-caching --enable-chunked-prefill \\
  --dtype bfloat16 --kv-cache-dtype fp8 --quantization modelopt_mixed \\
  --block-size 16 --load-format b12x \\
  --max-model-len 262144 --max-num-seqs $MAX_SEQS --max-num-batched-tokens $MAX_BATCHED \\
  --speculative-config '{"method":"mtp","num_speculative_tokens":$SPEC_TOKENS}' \\
  --gdn-decode-kernel b12x --linear-backend b12x --moe-backend b12x \\
  --no-enable-flashinfer-autotune --mm-encoder-tp-mode data \\
  --reasoning-parser qwen3 --tool-call-parser qwen3_xml --enable-auto-tool-choice \\
  --compilation-config '{"pass_config":{"fuse_act_quant":true}}' \\
  --gpu-memory-utilization $GMU $EPARG $PLEARG \$KEY $2
EOS
}

start() {   # start <node> <rank> <extra args>
  local n=$1 rank=$2 extra=$3 ip; ip=$(link_ip "$n")
  serve_script "$rank" "$extra" | on "$n" "mkdir -p ~/$CACHE_NAME/{vllm,flashinfer,b12x,triton}; cat > ~/$CACHE_NAME/serve.sh"
  on "$n" "docker run -d --name $CNAME --gpus all --network host --ipc host --shm-size 64g \
    --ulimit memlock=-1 --ulimit stack=67108864 --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    --device /dev/infiniband --cap-add SYS_NICE \
    -v \$HOME/.cache/huggingface:/root/.cache/huggingface:ro \
    -v \$HOME/$CACHE_NAME/vllm:/root/.cache/vllm -v \$HOME/$CACHE_NAME/flashinfer:/root/.cache/flashinfer \
    -v \$HOME/$CACHE_NAME/b12x:/root/.cache/b12x -v \$HOME/$CACHE_NAME/triton:/root/.triton \
    -v \$HOME/$CACHE_NAME/serve.sh:/root/.cache/serve.sh:ro \
    \$( [ -f \$HOME/$CACHE_NAME/api_key ] && echo -v \$HOME/$CACHE_NAME/api_key:/root/.cache/api_key:ro ) \
    -e HF_HUB_OFFLINE=1 -e VLLM_HOST_IP=$ip \
    -e NCCL_SOCKET_IFNAME=$IFACE -e GLOO_SOCKET_IFNAME=$IFACE -e NCCL_IB_HCA==$HCA -e NCCL_IB_GID_INDEX=3 \
    -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_CUMEM_ENABLE=0 \
    -e NCCL_NVLS_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=WARN \
    --entrypoint bash $IMAGE /root/.cache/serve.sh >/dev/null && echo started rank $rank"
}
echo "== head (rank 0, TP=$TP)"; start "$HEAD" 0 "--host 0.0.0.0 --port $PORT"
if [ "$TP" = 2 ]; then
  for i in $(seq 1 60); do on "$HEAD" "timeout 1 bash -c '</dev/tcp/$head_ip/$MASTER_PORT'" 2>/dev/null && break; sleep 5; done
  echo "== worker (rank 1)"; start "$WORKER" 1 "--headless"
fi

echo "== waiting for the API (docker logs -f $CNAME on the head to watch)"
AUTH=""; [ -n "${API_KEY:-}" ] && AUTH="-H 'Authorization: Bearer $API_KEY'"
t0=$(date +%s)
for i in $(seq 1 360); do
  if on "$HEAD" "curl -sf -m 5 $AUTH localhost:$PORT/v1/models" 2>/dev/null | grep -q "qwen3.8-flash-next"; then
    echo "ready after $(( $(date +%s) - t0 )) s"; break; fi
  for n in $NODES; do
    avail=$(on "$n" "awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo")
    if [ "$avail" -lt 2 ]; then
      echo "MemAvailable ${avail} GiB on $n: removing $CNAME"; for m in $NODES; do on "$m" "docker rm -f $CNAME >/dev/null"; done; exit 1; fi
    if ! on "$n" "docker ps -q -f name=^$CNAME\$" | grep -q .; then
      echo "$CNAME exited on $n:"; on "$n" "docker logs --tail 60 $CNAME 2>&1"; exit 1; fi
  done
  sleep 10
done
on "$HEAD" "docker logs $CNAME 2>&1 | grep -E 'GPU KV cache size|Maximum concurrency|Model loading took' | tail -3"
for n in $NODES; do on "$n" "free -g | awk '/Mem:/{print \"$n mem used/avail GiB:\", \$3, \$7}'"; done
