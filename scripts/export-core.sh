#!/usr/bin/env bash
# Compile and export the custom all-40-layer 3.0bpw + 4-bit MTP + unlocked sampling Hyperflare TP=2 core
# across 2x NVIDIA DGX Spark (GB10, sm_121, 121.6 GiB UMA each).
#
# Safety & Performance Features:
#   - Pre-warms FlashInfer sampling JIT on both Sparks before loading 106.89 GiB weights.
#   - Drops clean Linux page caches on both Sparks before launch so full ~118 GiB UMA is available.
#   - Arms a true-OOM freeze-guard on BOTH Sparks (triggers ONLY when MemAvailable < 128 MiB AND
#     SwapFree < 2 GiB for 10 consecutive seconds — prevents hard Spark freeze while avoiding
#     false kills during sequential NVMe weight flush).
#   - Omits --include-no-mtp (110 MTP graphs instead of 151) to keep ~1.5 GiB extra prep margin.
#   - Syncs only the public ~/.config/flare/development-publisher.json verification profile to worker
#     (never copies private signing keys).
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
source ./scripts/nodes.sh

check_workers
need_worker 1
detect_links

HEAD_ADDR="${LINK_HEAD_ADDR[1]:-$MASTER_ADDR}"
RENDEZVOUS="${HEAD_ADDR}:${EXPORT_RENDEZVOUS_PORT}"
TOKEN_FILE="$HOME/.config/flare/agent.token"

[[ -s "$FLARE_SRC_DIR/model.safetensors.index.json" ]] || die "staged checkpoint missing at $FLARE_SRC_DIR (run ./scripts/prepare.sh --only stage)"
[[ -x "$RECIPES_DIR/.venv/bin/ignition" ]] || die "ignition not found in $RECIPES_DIR/.venv (run ./scripts/prepare.sh --only recipes)"

# Ensure shared 64-byte checkpoint transport token exists on both Sparks (mode 600)
mkdir -p "$HOME/.config/flare" "$LOG_DIR"
if [[ ! -s "$TOKEN_FILE" ]]; then
  ( umask 077; python3 -c 'import secrets; print(secrets.token_hex(32), end="")' > "$TOKEN_FILE" )
  log "Generated checkpoint transport token in $TOKEN_FILE (mode 600)"
fi
worker 1 'mkdir -p "$HOME/.config/flare" "$HOME/logs"'
scp -q "$TOKEN_FILE" "$(worker_host 1):.config/flare/agent.token"
worker 1 'chmod 600 "$HOME/.config/flare/agent.token"'

# Verify both Sparks have clean memory (stop any running server first)
if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  die "A server is currently live on :$PORT — run ./stop.sh before compiling a core (cannot co-reside in 121 GiB UMA)"
fi

# Pre-warm FlashInfer sampling JIT on both Sparks while RAM is free
log "Pre-warming flashinfer.sampling JIT on both Sparks..."
export PATH="$RECIPES_DIR/.venv/bin:$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
python -c 'import torch, flashinfer.sampling; print("head flashinfer.sampling ok")'
worker 1 "export PATH=\"$WORKER_RECIPES_DIR/.venv/bin:\$HOME/.local/bin:/usr/local/cuda/bin:\$PATH\"; export CUDA_HOME=/usr/local/cuda; python -c 'import torch, flashinfer.sampling; print(\"worker flashinfer.sampling ok\")'"

# Drop clean page cache on both Sparks if passwordless sudo is available
sync
if sudo -n true 2>/dev/null; then
  echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null || true
fi
worker 1 'sync; if sudo -n true 2>/dev/null; then echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null || true; fi'

log "Pre-flight memory (head / worker):"
free -h | grep -E "Mem|Swap"
worker 1 'free -h | grep -E "Mem|Swap"'

LOG_R0="$LOG_DIR/ignition-export-rank0.log"
LOG_R1="$LOG_DIR/ignition-export-rank1.log"

log "Launching 2-Spark Ignition export (rendezvous $RENDEZVOUS, target $FLARE_EXPORT_REPO_ID)..."
log "Note: Cold SM121 autotuning + forward compile + 110 graph captures takes ~5-6h on first run (~3h with warm cache)."

# Start Rank 1 join on worker with true-OOM freeze-guard
worker 1 "
  export PATH=\"$WORKER_RECIPES_DIR/.venv/bin:\$HOME/.local/bin:/usr/local/cuda/bin:\$PATH\"
  export CUDA_HOME=/usr/local/cuda
  export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
  ignition join '$RENDEZVOUS' \
    --rank 1 --ranks 2 --gpu 0 \
    --checkpoint-token-file \"\$HOME/.config/flare/agent.token\" &
  IPID=\$!
  (
    low=0
    while kill -0 \"\$IPID\" 2>/dev/null; do
      avail_kb=\$(awk '/^MemAvailable:/ {print \$2}' /proc/meminfo)
      swap_free_kb=\$(awk '/^SwapFree:/ {print \$2}' /proc/meminfo)
      if (( avail_kb < 131072 && swap_free_kb < 2097152 )); then
        low=\$((low + 1))
        if (( low >= 5 )); then
          echo \"[freeze-guard] WORKER TRUE LOW MEM: MemAvailable=\${avail_kb}kB SwapFree=\${swap_free_kb}kB for 10s -> stopping rank 1\" >&2
          kill -TERM \"\$IPID\" 2>/dev/null || true
          sleep 3
          kill -KILL \"\$IPID\" 2>/dev/null || true
          exit 0
        fi
      else
        low=0
      fi
      sleep 2
    done
  ) &
  WPID=\$!
  wait \"\$IPID\"
  RC=\$?
  kill \"\$WPID\" 2>/dev/null || true
  exit \$RC
" > "$LOG_R1" 2>&1 &
PID_R1=$!

# Start Rank 0 export on head with matching true-OOM freeze-guard
set +e
(
  cd "$RECIPES_DIR"
  ignition export "$FLARE_SRC_DIR" \
    --repo-id "$FLARE_EXPORT_REPO_ID" \
    --ranks 2 --rendezvous "$RENDEZVOUS" --gpus 0 \
    --checkpoint-token-file "$TOKEN_FILE" \
    --compile-workers 1 \
    --max-concurrency 16 --prefill-chunk-size 4096 \
    --mtp-draft-tokens 5 \
    --speculative-token-capacity 96 --speculative-graph-budget 64 \
    --image-concurrency 1 \
    --draft-head-quantization nvfp4 --markov-head-quantization fp8 \
    --mla-compute-mode bf16 \
    --vocabulary-parallel-sampling --row-shard-prefill \
    --autotune-effort default &
  IPID=$!
  (
    low=0
    while kill -0 "$IPID" 2>/dev/null; do
      avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
      swap_free_kb=$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)
      if (( avail_kb < 131072 && swap_free_kb < 2097152 )); then
        low=$((low + 1))
        if (( low >= 5 )); then
          echo "[freeze-guard] HEAD TRUE LOW MEM: MemAvailable=${avail_kb}kB SwapFree=${swap_free_kb}kB for 10s -> stopping rank 0" >&2
          kill -TERM "$IPID" 2>/dev/null || true
          sleep 3
          kill -KILL "$IPID" 2>/dev/null || true
          exit 0
        fi
      else
        low=0
      fi
      sleep 2
    done
  ) &
  WPID=$!
  wait "$IPID"
  RC=$?
  kill "$WPID" 2>/dev/null || true
  exit $RC
) 2>&1 | tee "$LOG_R0"
RC0=${PIPESTATUS[0]}
wait "$PID_R1"
RC1=$?
set -e

if (( RC0 != 0 || RC1 != 0 )); then
  warn "Export failed (RC0=$RC0, RC1=$RC1). Last 30 lines of $LOG_R1:"
  tail -n 30 "$LOG_R1" >&2 || true
  exit 1
fi

# Sync ONLY the public verification profile (never private signing keys) to worker
if [[ -f "$HOME/.config/flare/development-publisher.json" ]]; then
  scp -q "$HOME/.config/flare/development-publisher.json" "$(worker_host 1):.config/flare/development-publisher.json"
  worker 1 'chmod 600 "$HOME/.config/flare/development-publisher.json"'
  log "Synced public development-publisher.json to worker ($(worker_host 1))"
fi

log "Export complete! Installed cores:"
"$FLARE_BIN" models list --core-cache "$FLARE_CORE_CACHE"
