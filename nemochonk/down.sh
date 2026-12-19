#!/usr/bin/env bash
# down.sh: stop Mistral 5 Nano on both nodes (the recipe's scripts/stop.sh, then stop the idle `nemochonk` container).
#   nemochonk/down.sh               # stop only
#   nemochonk/down.sh --fp4local    # stop, then bring back the live model: LIVE=1 SPEC_TOKENS=2 fp4local/up.sh (no API key)
#   nemochonk/down.sh --qwen        # stop, then relaunch the Qwen config C deployment (./start.sh --launch, ~11 min)
set -euo pipefail
. "$(dirname "$0")/lib.sh"
for n in "$HEAD" "$WORKER"; do
  on "$n" "docker inspect $CNAME >/dev/null 2>&1 || exit 0
    [ \"\$(docker inspect -f '{{.State.Running}}' $CNAME)\" = true ] && { cd $RECIPE_DIR && $(recipe_env) ./scripts/stop.sh; }
    docker stop $CNAME >/dev/null" < /dev/null || true
done
echo "Mistral 5 Nano stopped"
case "${1:-}" in
  --fp4local) LIVE=1 SPEC_TOKENS=2 "$ROOT/fp4local/up.sh" ;;
  --qwen) for n in "$WORKER" "$HEAD"; do drop_caches "$n"; done; on "$HEAD" "cd $REPO && ./start.sh --launch" ;;
esac
