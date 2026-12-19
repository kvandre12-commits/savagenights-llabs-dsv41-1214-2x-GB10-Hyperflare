#!/usr/bin/env bash
# Install and enable power-outage-resilient systemd user supervision for DeepSeek-V4.1-Flash-1214 (Hyperflare TP=2).
# Run on the primary DGX Spark (head). Idempotent.
#   ./autostart/install-autostart.sh          # install & enable
#   ./autostart/install-autostart.sh --now    # install, enable, and start/restart under systemd
#   ./autostart/install-autostart.sh --remove # disable and remove unit
set -euo pipefail

UNIT=dsv41-1214-hyperflare.service
ME=$(id -un)
HERE=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(cd "$HERE/.." && pwd)
UNIT_DIR="$HOME/.config/systemd/user"
say() { printf '[autostart] %s\n' "$*"; }

if [[ "${1:-}" == "--remove" ]]; then
  systemctl --user disable --now "$UNIT" 2>/dev/null || true
  rm -f "$UNIT_DIR/$UNIT"
  systemctl --user daemon-reload
  say "removed $UNIT for $ME"
  exit 0
fi

[[ -x "$REPO_DIR/start.sh" ]] || { say "missing $REPO_DIR/start.sh"; exit 1; }
[[ -f "$REPO_DIR/scripts/local.sh" ]] || { say "missing $REPO_DIR/scripts/local.sh"; exit 1; }

# 1. Enable linger so user systemd starts immediately at boot with nobody logged in
if [[ "$(loginctl show-user "$ME" -p Linger --value 2>/dev/null)" != "yes" ]]; then
  sudo loginctl enable-linger "$ME"
  say "enabled linger for $ME"
fi

# 2. Prevent boot collision with existing TensorFold services (disable only, never delete files)
for conflict in dsv41.service dsv41-1214.service; do
  if systemctl --user is-enabled "$conflict" >/dev/null 2>&1; then
    systemctl --user disable "$conflict"
    say "disabled $conflict to prevent UMA boot collision"
  fi
done

# 3. Render unit with actual repo path and enable
mkdir -p "$UNIT_DIR"
sed "s|__REPO_DIR__|${REPO_DIR}|g" "$HERE/$UNIT" > "$UNIT_DIR/$UNIT"
chmod 0644 "$UNIT_DIR/$UNIT"
systemctl --user daemon-reload
systemctl --user enable "$UNIT"
say "installed and enabled $UNIT (WorkingDirectory=$REPO_DIR, Linger=$(loginctl show-user "$ME" -p Linger --value))"

if [[ "${1:-}" == "--now" ]]; then
  (cd "$REPO_DIR" && ./stop.sh) || true
  systemctl --user restart "$UNIT"
  say "started $UNIT under systemd"
fi
