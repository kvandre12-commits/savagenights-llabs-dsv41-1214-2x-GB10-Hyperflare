#!/usr/bin/env bash
# Stop Hyperflare DeepSeek-V4.1-Flash-1214 ranks cleanly on both DGX Sparks, archive logs, and stop memguard.
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
source ./scripts/nodes.sh

mkdir -p "$LOG_DIR"
stamp=$(date +%Y%m%d-%H%M%S)

FLARE_PID0="$STATE_DIR/flare-rank0.pid"
FLARE_PID1_REMOTE='$HOME/.cache/dsv41-hyperflare/flare-rank1.pid'
FLARE_LOG0="$LOG_DIR/flare-rank0.log"
FLARE_LOG1_REMOTE='$HOME/.cache/dsv41-hyperflare/logs/flare-rank1.log'

if [[ -f "$FLARE_PID0" ]]; then
  p0=$(cat "$FLARE_PID0" 2>/dev/null || true)
  if [[ "$p0" =~ ^[0-9]+$ ]] && kill -0 "$p0" 2>/dev/null; then
    kill -TERM "$p0" 2>/dev/null || true
    for _ in $(seq 1 "${STOP_TIMEOUT:-30}"); do kill -0 "$p0" 2>/dev/null || break; sleep 1; done
    kill -9 -- "-$p0" "$p0" 2>/dev/null || kill -9 "$p0" 2>/dev/null || true
    [[ -f "$FLARE_LOG0" ]] && cp "$FLARE_LOG0" "$LOG_DIR/flare-rank0-${stamp}.log" 2>/dev/null || true
    log "Stopped Hyperflare rank 0 (pid $p0)"
  fi
  rm -f "$FLARE_PID0"
fi

if [[ -n "${WORKER:-}" ]] && worker 1 true 2>/dev/null; then
  worker 1 "if [[ -f $FLARE_PID1_REMOTE ]]; then p1=\$(cat $FLARE_PID1_REMOTE 2>/dev/null || true); if [[ \"\$p1\" =~ ^[0-9]+$ ]] && kill -0 \"\$p1\" 2>/dev/null; then kill -TERM \"\$p1\" 2>/dev/null || true; for _ in \$(seq 1 ${STOP_TIMEOUT:-30}); do kill -0 \"\$p1\" 2>/dev/null || break; sleep 1; done; kill -9 -- \"-\$p1\" \"\$p1\" 2>/dev/null || kill -9 \"\$p1\" 2>/dev/null || true; fi; rm -f $FLARE_PID1_REMOTE; fi" 2>/dev/null || true
  worker 1 "[[ -f $FLARE_LOG1_REMOTE ]] && cat $FLARE_LOG1_REMOTE" > "$LOG_DIR/flare-rank1-${stamp}.log" 2>/dev/null || rm -f "$LOG_DIR/flare-rank1-${stamp}.log"
fi

./scripts/memguard.sh stop "$STATE_DIR/memguard-hyperflare.pid" 2>/dev/null || true
if [[ -n "${WORKER:-}" ]] && worker 1 true 2>/dev/null; then
  worker 1 "[ -x \$HOME/.cache/dsv41-hyperflare/memguard.sh ] && \$HOME/.cache/dsv41-hyperflare/memguard.sh stop \$HOME/.cache/dsv41-hyperflare/memguard-hyperflare.pid; true" 2>/dev/null || true
fi
rm -f "$STATE_DIR/active-profile"
log "Stopped Hyperflare TP=2 cluster cleanly"
