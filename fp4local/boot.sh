#!/usr/bin/env bash
# boot.sh: runs on each node at boot (systemd user unit spark-fp4local.service, installed by fp4local/install_boot.sh).
# Restarts the FP4-Local container that fp4local/up.sh last created, with the same flags, if there is one. Switching to any
# other model removes that container (scripts/models.sh), so after a switch this does nothing at boot.
# The worker waits for the head's rendezvous port first, as up.sh does. The head and port are read from the node's serve.sh.
set -euo pipefail
CNAME=vllm_fp4local; SERVE=~/fp4local-cache/serve.sh
log() { echo "boot.sh: $*"; }
for i in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 5; done   # docker comes up after the user manager
docker info >/dev/null 2>&1 || { log "docker not available"; exit 1; }
docker inspect "$CNAME" >/dev/null 2>&1 || { log "no $CNAME container (another model was live, or it was stopped): nothing to do"; exit 0; }
[ "$(docker inspect -f '{{.State.Running}}' "$CNAME")" = true ] && { log "$CNAME already running"; exit 0; }
other=$(docker ps --format '{{.Names}}\t{{.Image}}' | awk -F'\t' '$2 !~ /^spark-quality:/ {print $1}')
[ -n "$other" ] && { log "refusing: other containers are running: $other"; exit 1; }
if grep -q -- '--headless' "$SERVE"; then
  addr=$(grep -o -- '--master-addr [^ ]*' "$SERVE" | cut -d' ' -f2); port=$(grep -o -- '--master-port [^ ]*' "$SERVE" | cut -d' ' -f2)
  log "worker: waiting for the head at $addr:$port"
  for i in $(seq 1 180); do timeout 1 bash -c "</dev/tcp/$addr/$port" 2>/dev/null && break; sleep 5; done
  timeout 1 bash -c "</dev/tcp/$addr/$port" 2>/dev/null || { log "head never opened $addr:$port"; exit 1; }
fi
docker start "$CNAME" >/dev/null && log "started $CNAME"
