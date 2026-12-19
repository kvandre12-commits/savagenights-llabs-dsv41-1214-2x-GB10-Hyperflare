#!/usr/bin/env bash
# Check live status of SAVAGENIGHTS DeepSeek-V4.1-Flash-1214 (Hyperflare TP=2) across both DGX Sparks.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
source ./scripts/nodes.sh
resolve_flare_profile

echo "=== Configured Hyperflare Profile ==="
echo "profile: $FLARE_PROFILE (mode=$FLARE_MODE, memory_limit=$FLARE_MEMORY_LIMIT, core=$FLARE_CORE)"
if [[ -f "$STATE_DIR/active-profile" ]]; then
  echo "active : $(cat "$STATE_DIR/active-profile" 2>/dev/null || true)"
fi

echo "=== Systemd Autostart ==="
systemctl --user is-enabled dsv41-1214-hyperflare.service 2>/dev/null | sed 's/^/enabled: /' || echo "enabled: not installed"
systemctl --user is-active dsv41-1214-hyperflare.service 2>/dev/null | sed 's/^/active : /' || true

echo "=== Hyperflare Native Ranks ==="
if [[ -f "$STATE_DIR/flare-rank0.pid" ]] && kill -0 "$(cat "$STATE_DIR/flare-rank0.pid" 2>/dev/null)" 2>/dev/null; then
  echo "head   : running (pid $(cat "$STATE_DIR/flare-rank0.pid"))"
else
  echo "head   : stopped"
fi
if [[ -n "${WORKER:-}" ]] && worker 1 true 2>/dev/null; then
  worker 1 'p=$(cat $HOME/.cache/dsv41-hyperflare/flare-rank1.pid 2>/dev/null || true); if [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null; then echo "worker : running (pid $p)"; else echo "worker : stopped"; fi'
else
  echo "worker : unreachable or WORKER not set"
fi

echo "=== Unified Memory (121 GiB UMA per Spark) ==="
printf "head   MemAvailable: %s GiB\n" "$(awk '/^MemAvailable:/ {printf "%.2f", $2/1048576}' /proc/meminfo)"
if [[ -n "${WORKER:-}" ]] && worker 1 true 2>/dev/null; then
  printf "worker MemAvailable: %s GiB\n" "$(worker 1 "awk '/^MemAvailable:/ {printf \"%.2f\", \$2/1048576}' /proc/meminfo")"
fi

echo "=== API (port $PORT) ==="
if curl -sf --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
  echo
  curl -sf --max-time 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null && echo
else
  echo "not listening on :$PORT"
fi
