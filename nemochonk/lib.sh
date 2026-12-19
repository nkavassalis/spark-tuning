# Shared helpers for nemochonk/*.sh. Sourced, not executed.
# Mistral 5 Nano Preview (mistralai/NemoChonk-Nano-95B-A7B-Preview: 95.2B total / 6.7B active, MXFP4 routed experts + MXFP8/BF16
# trunk, 1M context, 3-token MTP) on Mistral's vLLM fork, through tonyd2wild's GB10 recipe (pinned, unmodified): the fork's
# Blackwell MoE kernel needs tcgen05, which GB10 (sm_121) lacks, and the recipe's patch sends sm_121 down the Hopper route
# (Humming SM12x MXFP4 kernels, Triton sparse MQA). The recipe is single-node; up.sh adds TP=2 across both Sparks (optionally
# with expert parallelism) by passing the multi-node flags through the recipe's own start.sh.
# The checkpoint's own weights only: VARIANT stock or S2 (S2 = same weights, MXFP8 trunk on b12x; the recipe measured KL at the
# noise floor). The recipe's online re-quantization variants (E32/E/A/B/C/D) are refused (user's call, 2026-12-18).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -f "$ROOT/cluster.env" ] && . "$ROOT/cluster.env"   # untracked; see cluster.env.example
: "${HEAD:?set HEAD=user@head-host (cluster.env)}" "${WORKER:?set WORKER=user@worker-host (cluster.env)}"
REPO=${REPO:-Qwen3.8-Flash-Next-Dual-DGX-Sparks}
HF_REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
HF_REV=734979ee6f2e51b194a223139ce58b00f7a6dde2          # 2026-12-17 upload
MODEL_DIR=models/NemoChonk-Nano-95B-A7B-Preview          # relative to $HOME, both nodes (63.3 GB)
RECIPE_URL=https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark.git
RECIPE_COMMIT=340d87d68cd44bc9f7c4ee44d89de993028b1b9a   # 2026-12-18; fork 16916ca8 + patches/all_patches.diff
RECIPE_DIR=nemochonk-recipe                              # relative to $HOME, both nodes
NEMO_HOME=nemochonk                                      # relative to $HOME: fork clone, venv, caches, logs (/work in the container)
# The recipe's image (common.sh IMAGE): vllm-omni nightly, torch 2.14.0+cu132, flashinfer 0.7.6.post1 with the sm121a JIT cache.
IMAGE=vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1
CNAME=nemochonk                                          # the recipe's long-lived container (common.sh CONTAINER)
SERVED_NAME=nemochonk-nano                               # the recipe's --served-model-name
IFACE=${IFACE:-enp1s0f0np0}; HCA=${HCA:-rocep1s0f0}
PORT=${PORT:-8000}; MASTER_PORT=${MASTER_PORT:-29500}
on() { local n=$1; shift; ssh -o BatchMode=yes "$n" "$@"; }
link_ip() { on "$1" "ip -4 -o addr show $IFACE | awk '{print \$4}' | cut -d/ -f1"; }
# vm.drop_caches without sudo (SSH user is in the docker group): a privileged container.
drop_caches() { on "$1" "sync; docker run --rm --privileged --entrypoint sh $IMAGE -c 'echo 3 > /proc/sys/vm/drop_caches' && echo 'page cache dropped'"; }
# The recipe's env for a node: NEMO_HOME / MODEL_DIR as absolute paths on that node.
recipe_env() { echo "NEMO_HOME=\$HOME/$NEMO_HOME MODEL_DIR=\$HOME/$MODEL_DIR"; }
# make_container <node>: (re)create the recipe's container `nemochonk`, stopped processes and all, with the recipe's mounts
# (common.sh ensure_container) plus what TP=2 across two nodes needs: the RDMA device and the NCCL/CX7 env. The venv, fork and
# caches live in ~/nemochonk on the host, so recreating loses nothing. The recipe's ensure_container skips creation when the
# name exists. docker exec inherits this env, which is how it reaches vllm (start.sh forwards only its own knobs).
#   VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0: the fork's fused all-reduce + wide-residual kernel (on by default for TP 2-8) shares
#   memory through torch symmetric memory, which only works inside one machine ("Failed to send fd" across two Sparks,
#   2026-12-18). 0 is the fork's own switch to the unfused NCCL all-reduce it falls back to when the fused path is unavailable.
# NCCL_PROTO=<protocols>: passed to NCCL (unset = NCCL's own choice; 2026-12-19 prefill experiment, NEMOCHONK.md).
# INDEXER_HEADS=<n>: sets NEMO_INDEXER_HEADS for patch_indexer_heads.py (score the sparse-attention indexer over its real n
#   heads in Triton, not 32 padded ones in DeepGEMM); INDEXER_CHECK=<n> also compares the first n calls with DeepGEMM.
# DRAFT_VOCAB=<token-list JSON>: sets NEMO_DRAFT_VOCAB=/work/draft_vocab/<its name> for the pruned-vocabulary draft head
# (nemochonk/patch_draft_vocab.py; up.sh copies the file and patches the fork; the patch is a no-op without the variable).
make_container() {
  local n=$1 ip; ip=$(link_ip "$n")
  on "$n" "mkdir -p ~/$NEMO_HOME/logs ~/$NEMO_HOME/cache; docker rm -f $CNAME >/dev/null 2>&1 || true
    docker run -d --name $CNAME --gpus all --ipc=host --network host \
      --ulimit memlock=-1 --ulimit stack=67108864 --device /dev/infiniband \
      -v \$HOME/$NEMO_HOME:/work -v \$HOME/$MODEL_DIR:/model:ro -v \$HOME/$RECIPE_DIR:/recipe:ro \
      -e HF_HOME=/work/hfcache -e HF_HUB_OFFLINE=1 -e VLLM_HOST_IP=$ip -e VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0 ${INDEXER_HEADS:+-e NEMO_INDEXER_HEADS=$INDEXER_HEADS} ${INDEXER_CHECK:+-e NEMO_INDEXER_CHECK=$INDEXER_CHECK} ${DRAFT_VOCAB:+-e NEMO_DRAFT_VOCAB=/work/draft_vocab/$(basename "$DRAFT_VOCAB")} \
      -e NCCL_SOCKET_IFNAME=$IFACE -e GLOO_SOCKET_IFNAME=$IFACE -e NCCL_IB_HCA==$HCA -e NCCL_IB_GID_INDEX=3 \
      -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_CUMEM_ENABLE=0 \
      -e NCCL_NVLS_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=WARN ${NCCL_PROTO:+-e NCCL_PROTO=$NCCL_PROTO} \
      --entrypoint sleep $IMAGE infinity >/dev/null
    docker exec $CNAME git config --global --add safe.directory /work/src"
}
