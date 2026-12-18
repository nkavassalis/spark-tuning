#!/usr/bin/env bash
# setup_nodes.sh: prepare both Sparks for Mistral 5 Nano. Does not stop anything (the head can keep serving another model):
#   1. the recipe at RECIPE_COMMIT on both nodes (~/nemochonk-recipe);
#   2. the weights on the worker, in a container capped at DL_MEM (page cache included), every file checked against the sha256
#      in the HF tree at HF_REV; then the head pulls them from the worker over the CX7 link (rsync);
#   3. the recipe's container `nemochonk`, created here with the RDMA device and the NCCL/CX7 env TP=2 needs (the recipe's
#      ensure_container makes a single-node one and skips creation when the name exists; mounts are the same as the recipe's);
#   4. the recipe's scripts/install.sh on each node: fork at its pinned commit + patches + venv, nothing compiled.
# Idempotent: finished files are re-hashed and skipped, partial ones resumed, install.sh skips what is done.
#   nemochonk/setup_nodes.sh
set -euo pipefail
. "$(dirname "$0")/lib.sh"
DL_MEM=${DL_MEM:-2g}

for n in "$HEAD" "$WORKER"; do
  echo "== $n: recipe @ ${RECIPE_COMMIT:0:8}, image"
  on "$n" "[ -d $RECIPE_DIR/.git ] || git clone -q $RECIPE_URL $RECIPE_DIR; cd $RECIPE_DIR && git fetch -q origin && git checkout -q $RECIPE_COMMIT && git log -1 --format='  %h %cs %s'"
  on "$n" "docker image inspect $IMAGE >/dev/null 2>&1 || docker pull -q $IMAGE"
done

# Weights on the worker. Names and hashes from the HF tree API (LFS oid = sha256); small files have no oid and are fetched as is.
files=$(curl -fsSL "https://huggingface.co/api/models/$HF_REPO/tree/$HF_REV" | python3 -I -c '
import json, sys
for f in json.load(sys.stdin):
    if f["path"] != ".gitattributes": print(f["path"], f.get("lfs", {}).get("oid", "-"))')
[ "$(grep -c safetensors$ <<<"$(cut -d' ' -f1 <<<"$files")")" = 4 ] || { echo "expected 4 shards, got: $files"; exit 1; }
count=$(wc -l <<<"$files")
echo "== worker: $HF_REPO @ ${HF_REV:0:8} -> ~/$MODEL_DIR ($count files)"
# No HF token is mounted or sent: the repo is public, and a stale token turns every request into a 401.
on "$WORKER" "mkdir -p ~/$MODEL_DIR && docker run --rm -i --name nemochonk-download --memory $DL_MEM --memory-swap $DL_MEM \
  --user \$(id -u):\$(id -g) -v \$HOME/$MODEL_DIR:/d -w /d --entrypoint bash $IMAGE -c '
    set -euo pipefail; c=0
    while read -r f sum; do c=\$((c+1))
      if [ -s \"\$f\" ] && { [ \"\$sum\" = - ] || [ \"\$(sha256sum \"\$f\" | cut -d\" \" -f1)\" = \"\$sum\" ]; }; then echo \"  \$f present\"; continue; fi
      curl -fsSL --retry 5 --retry-all-errors -C - -o \"\$f\" https://huggingface.co/$HF_REPO/resolve/$HF_REV/\$f ||
        curl -fsSL --retry 5 -o \"\$f\" https://huggingface.co/$HF_REPO/resolve/$HF_REV/\$f
      [ \"\$sum\" = - ] || [ \"\$(sha256sum \"\$f\" | cut -d\" \" -f1)\" = \"\$sum\" ] || { echo \"\$f: sha256 mismatch\"; rm -f \"\$f\"; exit 1; }
      echo \"  \$f ok\"
    done
    [ \$c = $count ] || { echo \"read \$c of $count file names\"; exit 1; }' <<<\"$files\""

worker_ip=$(link_ip "$WORKER")
echo "== head: rsync the weights from the worker over $IFACE"
on "$HEAD" "mkdir -p ~/$MODEL_DIR && rsync -a --info=progress2 --no-inc-recursive $worker_ip:$MODEL_DIR/ $MODEL_DIR/" | tr '\r' '\n' | tail -1
# rsync -a keeps the bytes; re-check the shards on the head anyway (a truncated copy would only show at load time).
sums=$(grep -v ' -$' <<<"$files" | awk '{print $2"  "$1}')
on "$HEAD" "cd ~/$MODEL_DIR && sha256sum -c --quiet" <<<"$sums" && echo "  head: sha256 ok"

for n in "$HEAD" "$WORKER"; do
  echo "== $n: container $CNAME (link $IFACE)"
  on "$n" "docker inspect $CNAME >/dev/null 2>&1" || { make_container "$n"; echo "  created"; }
  echo "== $n: recipe install.sh (fork + patches + venv)"
  on "$n" "cd $RECIPE_DIR && $(recipe_env) ./scripts/install.sh 2>&1 | tail -3" < /dev/null
done
# The container stays up idling on `sleep infinity` (the recipe's design). It holds no model until up.sh starts vllm in it,
# but stop it here so a later `up.sh` of another model doesn't see a running container on either node.
for n in "$HEAD" "$WORKER"; do on "$n" "docker stop $CNAME >/dev/null && echo '$CNAME stopped on node'"; done
echo "setup done. Next (stops every other model): nemochonk/up.sh"
