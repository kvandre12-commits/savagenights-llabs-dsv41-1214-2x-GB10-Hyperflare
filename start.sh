#!/usr/bin/env bash
# Start DeepSeek-V4.1-Flash-1214 (SAVAGENIGHTS 3.0bpw Hyperflare TP=2) across 2x DGX Spark (GB10) on port 8889.
#
# Usage:
#   ./start.sh                                           # launch default (SAVAGENIGHTS 3.0bpw, -3.2G, 1M KV, unlocked sampling)
#   ./start.sh restart                                   # stop any running rank first, then launch
#   ./start.sh --mode resident-scales restart            # enable RAM-resident Engram scales (-1.6G, 246K KV)
#   ./start.sh --profile aliasocracy restart             # launch upstream Aliasocracy 2.92bpw core (locked temp=1.0)
#   FOREGROUND=1 ./start.sh                              # supervisor mode for systemd (streams rank 0 logs, watches rank 1)
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
source ./scripts/nodes.sh

DO_RESTART=0
EXTRA_SERVE_ARGS=()
while (( $# )); do
  case "$1" in
    restart) DO_RESTART=1 ;;
    --profile) shift; FLARE_PROFILE="${1:-}"; [[ -n "$FLARE_PROFILE" ]] || die "--profile requires savage3bpw or aliasocracy" ;;
    --profile=*) FLARE_PROFILE="${1#--profile=}" ;;
    --mode) shift; FLARE_MODE="${1:-}"; [[ -n "$FLARE_MODE" ]] || die "--mode requires default or resident-scales" ;;
    --mode=*) FLARE_MODE="${1#--mode=}" ;;
    --memory-limit) shift; FLARE_MEMORY_LIMIT="${1:-}" ;;
    --memory-limit=*) FLARE_MEMORY_LIMIT="${1#--memory-limit=}" ;;
    *) EXTRA_SERVE_ARGS+=("$1") ;;
  esac
  shift
done
set -- "${EXTRA_SERVE_ARGS[@]}"

resolve_flare_profile

if (( DO_RESTART )); then
  ./stop.sh || true
fi

FLARE_PID0="$STATE_DIR/flare-rank0.pid"
FLARE_PID1_REMOTE='$HOME/.cache/dsv41-hyperflare/flare-rank1.pid'
FLARE_LOG0="$LOG_DIR/flare-rank0.log"
FLARE_LOG1_REMOTE='$HOME/.cache/dsv41-hyperflare/logs/flare-rank1.log'

flare_running_here() {
  local p=""
  [[ -f "$FLARE_PID0" ]] && p=$(cat "$FLARE_PID0" 2>/dev/null || true)
  [[ "$p" =~ ^[0-9]+$ ]] && kill -0 "$p" 2>/dev/null && grep -qa flare "/proc/$p/cmdline" 2>/dev/null
}
flare_running_worker() {
  worker 1 "p=\$(cat $FLARE_PID1_REMOTE 2>/dev/null || true); [[ \"\$p\" =~ ^[0-9]+$ ]] && kill -0 \"\$p\" 2>/dev/null && grep -qa flare \"/proc/\$p/cmdline\" 2>/dev/null" 2>/dev/null
}

# 1. Boot-time readiness checks
check_workers
need_worker 1

# Mutual exclusion with large Docker containers (cannot co-reside in 2x 128 GB UMA)
for c in dsv41-1214-exl3-tf dsv41-1017-exl3-tf; do
  if [[ "$(docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null || true)" == true ]] || \
     [[ "$(worker 1 "docker inspect -f '{{.State.Running}}' '$c' 2>/dev/null || true" 2>/dev/null || true)" == true ]]; then
    die "$c is running on one of the Sparks; stop it before starting Hyperflare"
  fi
done

if [[ "${FOREGROUND:-0}" != 1 ]] && flare_running_here && flare_running_worker; then
  log "Hyperflare 1214 is already running on both Sparks (port $PORT)."
  exit 0
fi

[[ -x "$FLARE_BIN" ]] || die "flare CLI not found at $FLARE_BIN on primary Spark"
worker 1 "test -x $FLARE_WORKER_BIN" || die "flare CLI not found at $FLARE_WORKER_BIN on worker $(worker_host 1)"

detect_links
rendezvous="${LINK_HEAD_ADDR[1]:-$MASTER_ADDR}:$FLARE_RENDEZVOUS_PORT"
log "Profile: flare/$FLARE_PROFILE ($FLARE_MODE, core=$FLARE_CORE) | rendezvous $rendezvous (head RoCE ${NODE_HCAS[0]}, worker RoCE ${NODE_HCAS[1]})"

# Clean any orphaned single-rank flare process
if flare_running_here || flare_running_worker; then
  ./stop.sh || true
fi

if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  die "port $PORT is already in use"
fi

# Unified memory preflight with settle wait
min_gb="${MIN_AVAIL_GIB:-110}"
wait_s="${MIN_AVAIL_WAIT_S:-30}"
waited=0
while true; do
  here_gb=$(awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)
  worker_gb=$(worker 1 "awk '/^MemAvailable:/ {printf \"%.1f\", \$2 / 1048576}' /proc/meminfo")
  if awk -v a="$here_gb" -v b="$worker_gb" -v m="$min_gb" 'BEGIN {exit !(a >= m && b >= m)}'; then
    break
  fi
  if (( waited >= wait_s )); then
    die "insufficient MemAvailable (need >= ${min_gb} GiB): head=${here_gb} GiB, worker=${worker_gb} GiB"
  fi
  sleep 2
  waited=$((waited + 2))
done
log "Pre-launch MemAvailable: head=${here_gb} GiB, worker=${worker_gb} GiB"

mkdir -p "$STATE_DIR" "$LOG_DIR"
worker 1 "mkdir -p \$HOME/.cache/dsv41-hyperflare/logs"

# Start isolated memguard watching native flare PID files on both Sparks
if awk -v g="$MEMGUARD_GIB" 'BEGIN {exit !(g > 0)}'; then
  ./scripts/memguard.sh start "pid:$FLARE_PID0" "$MEMGUARD_GIB" "$LOG_DIR/memguard-hyperflare.log" "$STATE_DIR/memguard-hyperflare.pid" "$MEMGUARD_HOLD_S" "$MEMGUARD_HARD_GIB"
  worker 1 "cat > \$HOME/.cache/dsv41-hyperflare/memguard.sh && chmod +x \$HOME/.cache/dsv41-hyperflare/memguard.sh" < ./scripts/memguard.sh
  worker 1 "\$HOME/.cache/dsv41-hyperflare/memguard.sh start \"pid:$FLARE_PID1_REMOTE\" $MEMGUARD_GIB \$HOME/.cache/dsv41-hyperflare/logs/memguard-hyperflare.log \$HOME/.cache/dsv41-hyperflare/memguard-hyperflare.pid $MEMGUARD_HOLD_S $MEMGUARD_HARD_GIB"
fi

mode_args=(--memory-limit "$FLARE_MEMORY_LIMIT")
if [[ "$FLARE_MODE" == "resident-scales" ]]; then
  mode_args+=(--embedding-table-resident-scales)
  if [[ "$FLARE_PROFILE" == "savage3bpw" && "$FLARE_EXTRA_ARGS" != *"--embedding-table-cache-size"* ]]; then
    mode_args+=(--embedding-table-cache-size 256M)
  fi
fi
[[ "$FLARE_NO_MTP" == 1 ]] && mode_args+=(--no-mtp)

trust_args=()
if [[ -n "$FLARE_PUBLISHER_FINGERPRINT" && -n "$FLARE_PUBLISHER_NAMESPACE" ]]; then
  trust_args+=(--dangerously-approve-key "$FLARE_PUBLISHER_FINGERPRINT" --dangerously-accept-publisher "$FLARE_PUBLISHER_NAMESPACE")
fi
[[ -n "$FLARE_PUBLISHER_KEYS" && -f "$FLARE_PUBLISHER_KEYS" ]] && trust_args+=(--publisher-keys "$FLARE_PUBLISHER_KEYS")

extra_arr=()
[[ -n "$FLARE_EXTRA_ARGS" ]] && read -r -a extra_arr <<< "$FLARE_EXTRA_ARGS"

active_profile_id="savagenights-3bpw-flare-${FLARE_MODE}"
[[ "$FLARE_PROFILE" == "aliasocracy" ]] && active_profile_id="flare-2.9bpw-${FLARE_MODE}"
printf '%s\n' "$active_profile_id" > "$STATE_DIR/active-profile"

# Launch Rank 0 on primary Spark
r0=(
  "$FLARE_BIN" run "$FLARE_CORE"
  --rank 0 --rendezvous "$rendezvous"
  --host "$HOST" --port "$PORT"
  --served-model-name "$SERVED_NAME"
  --core-cache "$FLARE_CORE_CACHE"
  "${mode_args[@]}" "${trust_args[@]}" "${extra_arr[@]}" "$@"
)
if [[ "$API_KEY" == 1 ]]; then
  api_key_ensure
  r0+=(--api-key-file "$API_KEY_FILE")
fi
log "Starting Hyperflare rank 0 on primary Spark (port $PORT, profile=$FLARE_PROFILE, mode=$FLARE_MODE)"
setsid nohup "${r0[@]}" > "$FLARE_LOG0" 2>&1 < /dev/null &
echo $! > "$FLARE_PID0"

# Launch Rank 1 on secondary Spark
mode_q="" trust_q="" extra_q=""
for x in "${mode_args[@]}"; do mode_q+=$(printf '%q ' "$x"); done
if [[ -n "$FLARE_PUBLISHER_FINGERPRINT" && -n "$FLARE_PUBLISHER_NAMESPACE" ]]; then
  trust_q=$(printf '%q %q %q %q ' --dangerously-approve-key "$FLARE_PUBLISHER_FINGERPRINT" --dangerously-accept-publisher "$FLARE_PUBLISHER_NAMESPACE")
fi
for x in "${extra_arr[@]}"; do extra_q+=$(printf '%q ' "$x"); done
worker_keys_snippet=""
if [[ -n "$FLARE_WORKER_PUBLISHER_KEYS" ]]; then
  worker_keys_snippet="WKEYS=\"\"; [ -f $FLARE_WORKER_PUBLISHER_KEYS ] && WKEYS=\"--publisher-keys $FLARE_WORKER_PUBLISHER_KEYS\"; "
fi
log "Starting Hyperflare rank 1 on worker ($(worker_host 1))"
worker 1 "${worker_keys_snippet}setsid nohup env HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 $FLARE_WORKER_BIN run --rank 1 --rendezvous $rendezvous --core-cache $FLARE_WORKER_CORE_CACHE ${mode_q}${trust_q}\$WKEYS ${extra_q}> $FLARE_LOG1_REMOTE 2>&1 < /dev/null & echo \$! > $FLARE_PID1_REMOTE" \
  || { ./stop.sh || true; die "could not start Hyperflare rank 1 on worker"; }

# Supervisor mode (FOREGROUND=1) for systemd
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  pid0=$(cat "$FLARE_PID0")
  trap 'kill "${watch:-}" 2>/dev/null || true; ./stop.sh || true; exit 0' TERM INT
  (
    ssh_miss=0
    while sleep 15; do
      flare_running_here || exit 0
      if ! worker 1 true 2>/dev/null; then
        ssh_miss=$((ssh_miss + 1))
        warn "worker $(worker_host 1) unreachable over ssh (${ssh_miss}/3)"
        (( ssh_miss < 3 )) && continue
        warn "worker $(worker_host 1) lost after 3 checks: stopping Hyperflare rank 0"
        kill -TERM "$pid0" 2>/dev/null || true
        exit 1
      fi
      ssh_miss=0
      flare_running_worker && continue
      warn "Hyperflare rank 1 on $(worker_host 1) exited: stopping rank 0"
      kill -TERM "$pid0" 2>/dev/null || true
      exit 1
    done
  ) &
  watch=$!
  tail -n +1 -f "$FLARE_LOG0" --pid="$pid0" 2>/dev/null || true
  kill "$watch" 2>/dev/null || true
  wait "$watch" 2>/dev/null || true
  ./stop.sh >/dev/null 2>&1 || true
  exit 1
fi

# Interactive mode: wait until /v1/models responds
start_s=$SECONDS
timeout_s="${WAIT_TIMEOUT:-900}"
until curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
  if ! flare_running_here || ! flare_running_worker; then
    tail -n 30 "$FLARE_LOG0" >&2 || true
    worker 1 "tail -n 30 $FLARE_LOG1_REMOTE" >&2 || true
    ./stop.sh || true
    die "a Hyperflare rank exited before server became ready"
  fi
  (( SECONDS - start_s < timeout_s )) || die "timed out after ${timeout_s}s waiting for :$PORT"
  sleep 3
done
here_after=$(awk '/^MemAvailable:/ {printf "%.2f", $2 / 1048576}' /proc/meminfo)
worker_after=$(worker 1 "awk '/^MemAvailable:/ {printf \"%.2f\", \$2 / 1048576}' /proc/meminfo")
log "LIVE [flare/$FLARE_PROFILE/$FLARE_MODE] on http://0.0.0.0:$PORT/v1 ($SERVED_NAME) in $((SECONDS - start_s))s | MemAvailable: head=${here_after} GiB, worker=${worker_after} GiB"
