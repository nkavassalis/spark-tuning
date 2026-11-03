#!/usr/bin/env bash
# install_boot.sh: make the live FP4-Local come back by itself after a reboot or power cut. On both nodes, installs
# fp4local/boot.sh as ~/fp4local-cache/boot.sh plus a systemd *user* unit spark-fp4local.service, and enables linger so the unit
# runs at boot without a login. No root needed (loginctl enable-linger for your own user).
#   fp4local/install_boot.sh               # install / update
#   fp4local/install_boot.sh --uninstall   # remove the unit (linger is left as it is)
# Logs: journalctl --user -u spark-fp4local on each node.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); . "$ROOT/fp4local/lib.sh"
UNIT='[Unit]
Description=Restart the FP4-Local vLLM container left by fp4local/up.sh (spark-tuning)
[Service]
Type=oneshot
ExecStart=%h/fp4local-cache/boot.sh
TimeoutStartSec=20min
[Install]
WantedBy=default.target'
for n in "$HEAD" "$WORKER"; do
  if [ "${1:-}" = --uninstall ]; then
    on "$n" "systemctl --user disable --now spark-fp4local.service 2>/dev/null; rm -f ~/.config/systemd/user/spark-fp4local.service ~/fp4local-cache/boot.sh; systemctl --user daemon-reload" < /dev/null
    echo "removed on $n"; continue
  fi
  on "$n" "mkdir -p ~/fp4local-cache ~/.config/systemd/user; cat > ~/fp4local-cache/boot.sh; chmod 755 ~/fp4local-cache/boot.sh" < "$ROOT/fp4local/boot.sh"
  printf '%s\n' "$UNIT" | on "$n" "cat > ~/.config/systemd/user/spark-fp4local.service"
  on "$n" 'systemctl --user daemon-reload && systemctl --user enable spark-fp4local.service 2>&1 | grep -v "^Created symlink" || true
    loginctl enable-linger "$USER" && echo "linger=$(loginctl show-user "$USER" -p Linger --value) enabled=$(systemctl --user is-enabled spark-fp4local.service)"' < /dev/null
done
