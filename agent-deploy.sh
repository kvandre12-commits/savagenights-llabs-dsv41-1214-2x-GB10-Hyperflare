#!/usr/bin/env bash
# SAVAGENIGHTS LLABS — AI-Agent-friendly stepwise deployment controller for DeepSeek-V4.1-Flash-1214
# (All-40-Layer EXL3 3.0bpw + 4-bit MTP + Unlocked Sampling · NVIDIA Hyperflare TP=2 on 2x GB10).
#
# Usage:
#   ./agent-deploy.sh --status            # emit JSON state of both Sparks + every phase + next_step recommendation
#   ./agent-deploy.sh --step <phase>      # run one phase: preflight|flare|recipes|download|exl3|convert|stage|export|autostart|start|smoke|stop
#   ./agent-deploy.sh --all               # run all remaining steps end-to-end
#   ./agent-deploy.sh --init <user@ip>    # initialize scripts/local.sh with WORKER=<user@ip>
#   ./agent-deploy.sh --doctor            # print actionable checks for common 2x DGX Spark failure modes
set -euo pipefail
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
cd "$(dirname "$(readlink -f "$0")")"

if [[ "${1:-}" == "--init" ]]; then
  shift
  w="${1:-}"
  [[ -n "$w" ]] || { echo "usage: ./agent-deploy.sh --init user@<worker-200g-ip>" >&2; exit 2; }
  cp -n scripts/local.sh.example scripts/local.sh 2>/dev/null || true
  sed -i "s|^WORKER=.*|WORKER=${w}|" scripts/local.sh
  echo "{\"initialized\": true, \"local_sh\": \"$PWD/scripts/local.sh\", \"worker\": \"$w\"}"
  exit 0
fi

source ./scripts/config.sh
source ./scripts/nodes.sh
resolve_flare_profile
mkdir -p "$LOG_DIR" "$STATE_DIR"

emit_status() {
  python3 - "$PWD" <<'PY'
import json, os, shutil, subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])

def sh(cmd, timeout=15):
    try:
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except Exception as e:
        return 1, "", str(e)

def env_vars():
    rc, out, _ = sh(
        f"cd '{root}' && source ./scripts/config.sh && resolve_flare_profile && printf '%s\\n' "
        "\"WORKER=$WORKER\" \"PORT=$PORT\" \"FLARE_RENDEZVOUS_PORT=$FLARE_RENDEZVOUS_PORT\" "
        "\"SERVED_NAME=$SERVED_NAME\" \"FLARE_PROFILE=$FLARE_PROFILE\" \"FLARE_MODE=$FLARE_MODE\" "
        "\"FLARE_CORE=$FLARE_CORE\" \"FLARE_BIN=$FLARE_BIN\" \"FLARE_CORE_CACHE=$FLARE_CORE_CACHE\" "
        "\"HF_CACHE=$HF_CACHE\" \"MODEL_ID=$MODEL_ID\" \"MODEL_REVISION=$MODEL_REVISION\" "
        "\"ENGRAM_ID=$ENGRAM_ID\" \"ENGRAM_REVISION=$ENGRAM_REVISION\" \"RECIPES_DIR=$RECIPES_DIR\" "
        "\"CONVERTED_DIR=$CONVERTED_DIR\" \"FLARE_SRC_DIR=$FLARE_SRC_DIR\" \"EXL3_BUILD_DIR=$EXL3_BUILD_DIR\""
    )
    d = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v
    return d

cfg = env_vars()
worker = cfg.get("WORKER", "")
hf = Path(cfg["HF_CACHE"])
snap = hf / "hub" / f"models--{cfg['MODEL_ID'].replace('/', '--')}" / "snapshots" / cfg["MODEL_REVISION"]
esnap = hf / "hub" / f"models--{cfg['ENGRAM_ID'].replace('/', '--')}" / "snapshots" / cfg["ENGRAM_REVISION"]

def mem_avail_local():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1048576.0, 2)
    return None

def disk_free_local(path):
    st = shutil.disk_usage(path)
    return round(st.free / (1024**3), 1)

def w_sh(cmd, timeout=15):
    if not worker:
        return 1, "", "WORKER not configured"
    try:
        r = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", worker, cmd],
            capture_output=True, text=True, timeout=timeout,
        )
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except Exception as e:
        return 1, "", str(e)

def safe_float(s):
    try:
        return float(s)
    except Exception:
        return None

w_ok = (w_sh("true")[0] == 0) if worker else False
w_mem = safe_float(w_sh("awk '/^MemAvailable:/ {printf \"%.2f\", $2/1048576}' /proc/meminfo")[1]) if w_ok else None
w_disk = safe_float(w_sh("df -B1 --output=avail \"$HOME\" | tail -1 | awk '{printf \"%.1f\", $1/1073741824}'")[1]) if w_ok else None

flare_head = Path(cfg["FLARE_BIN"]).is_file()
flare_worker = (w_sh("test -x \"$HOME/.local/bin/flare\"")[0] == 0) if w_ok else False
recipes_head = (Path(cfg["RECIPES_DIR"]) / ".venv" / "bin" / "ignition").is_file()
recipes_worker = (w_sh("test -x \"$HOME/hyperflare-recipes/.venv/bin/ignition\"")[0] == 0) if w_ok else False

pixelml_shards = len(list(snap.glob("model-*.safetensors"))) if snap.is_dir() else 0
engram_present = (esnap / "model-00047-of-00048.safetensors").is_file() and (esnap / "model-00048-of-00048.safetensors").is_file()
state_dir = root / "state"
p_stamp = state_dir / f"sha256-pixelml-{cfg['MODEL_REVISION'][:8]}.json"
e_stamp = state_dir / f"sha256-engram-{cfg['ENGRAM_REVISION'][:8]}.json"
download_ok = (
    pixelml_shards >= 46 and engram_present
    and p_stamp.is_file() and len(json.loads(p_stamp.read_text())) >= 67
    and e_stamp.is_file() and len(json.loads(e_stamp.read_text())) >= 4
)
conv_dir = Path(cfg["CONVERTED_DIR"])
conv_shards = len(list(conv_dir.glob("model-*-of-00047.safetensors"))) if conv_dir.is_dir() else 0
conv_ok = conv_shards >= 46 and (conv_dir / "model.safetensors.index.json").is_file()
exl3_ok = conv_ok or (Path(cfg["EXL3_BUILD_DIR"]) / "site-packages" / "exllamav3").is_dir()
stage_dir = Path(cfg["FLARE_SRC_DIR"])
stage_ok = (stage_dir / "model.safetensors.index.json").is_file() and (stage_dir / "model-00048-of-00048.safetensors").exists()
core_base = cfg["FLARE_CORE"].split("@")[0]
export_ok = (Path(cfg["FLARE_CORE_CACHE"]) / "models" / core_base).is_dir() or (Path(cfg["FLARE_CORE_CACHE"]) / "models" / "dsv41-1214-flare-src").is_dir()

autostart_enabled = sh("systemctl --user is-enabled dsv41-1214-hyperflare.service >/dev/null 2>&1")[0] == 0
linger_yes = sh("loginctl show-user $(id -un) -p Linger --value")[1] == "yes"
live_ok = sh(f"curl -sf --max-time 3 http://127.0.0.1:{cfg['PORT']}/health >/dev/null 2>&1")[0] == 0

phases = {
    "local_config": (root / "scripts/local.sh").is_file() and bool(worker),
    "preflight": w_ok,
    "flare": flare_head and flare_worker,
    "recipes": recipes_head and recipes_worker,
    "download": download_ok or conv_ok,
    "exl3": exl3_ok,
    "convert": conv_ok,
    "stage": stage_ok,
    "export": export_ok,
    "autostart": autostart_enabled and linger_yes,
    "live": live_ok,
}

order = ["local_config", "preflight", "flare", "recipes", "download", "exl3", "convert", "stage", "export", "autostart", "live"]
next_step = "smoke"
for p in order:
    if not phases[p]:
        next_step = "init" if p == "local_config" else ("start" if p == "live" else p)
        break

print(json.dumps({
    "model": cfg["SERVED_NAME"],
    "profile": cfg["FLARE_PROFILE"],
    "mode": cfg["FLARE_MODE"],
    "core": cfg["FLARE_CORE"],
    "port": int(cfg["PORT"]),
    "worker": worker or None,
    "head": {"mem_available_gib": mem_avail_local(), "disk_free_gib": disk_free_local(hf if hf.exists() else root)},
    "secondary": {"ssh_ok": w_ok, "mem_available_gib": w_mem, "disk_free_gib": w_disk},
    "progress": {
        "flare_head": flare_head,
        "flare_worker": flare_worker,
        "converted_shards": f"{conv_shards}/47",
        "stage_ready": stage_ok,
        "exported_core": export_ok,
        "linger": linger_yes,
    },
    "phases": phases,
    "next_step": next_step,
}, indent=2))
PY
}

run_doctor() {
  echo "=== SAVAGENIGHTS LLABS | 2x DGX Spark Hyperflare Doctor ==="
  echo "1. Hostname / arch : $(hostname) / $(uname -m)"
  echo "2. Local GPUs      : $(nvidia-smi -L 2>/dev/null || echo 'FAILED')"
  echo "3. Local MemAvail  : $(awk '/^MemAvailable:/ {printf "%.2f GiB", $2/1048576}' /proc/meminfo)"
  echo "4. Local Disk Free : $(df -h "$HOME" | tail -1)"
  echo "5. Local flare CLI : $("$FLARE_BIN" --version 2>&1 || echo missing)"
  echo "6. Linger          : $(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null || echo unknown)"
  if [[ -n "${WORKER:-}" ]]; then
    echo "7. Worker SSH      : $(worker 1 'hostname; nvidia-smi -L' 2>&1 | tr '\n' ' ')"
    echo "8. Worker flare    : $(worker 1 "$FLARE_WORKER_BIN --version 2>&1 || echo missing")"
    echo "9. Worker MemAvail : $(worker 1 "awk '/^MemAvailable:/ {printf \"%.2f GiB\", \$2/1048576}' /proc/meminfo" 2>&1)"
    echo "10. Worker Disk    : $(worker 1 'df -h "$HOME" | tail -1' 2>&1)"
  else
    echo "7. Worker SSH      : WORKER not set in scripts/local.sh"
  fi
}

run_step() {
  local step="$1"; shift || true
  local logfile="$LOG_DIR/agent-${step}.log"
  case "$step" in
    preflight|flare|recipes|download|exl3|convert|stage|export)
      ./scripts/prepare.sh --only "$step" "$@" 2>&1 | tee "$logfile"
      ;;
    autostart)
      ./autostart/install-autostart.sh 2>&1 | tee "$logfile"
      ;;
    start)
      if systemctl --user is-enabled dsv41-1214-hyperflare.service >/dev/null 2>&1; then
        systemctl --user restart dsv41-1214-hyperflare.service
        t0=$SECONDS
        until curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
          systemctl --user is-active --quiet dsv41-1214-hyperflare.service || { journalctl --user -u dsv41-1214-hyperflare -n 30 --no-pager; exit 1; }
          (( SECONDS - t0 < 600 )) || die "timed out waiting for :$PORT"
          sleep 3
        done
        echo "dsv41-1214-hyperflare.service LIVE on :$PORT in $((SECONDS - t0))s" | tee "$logfile"
      else
        ./start.sh restart 2>&1 | tee "$logfile"
      fi
      ;;
    smoke)
      python3 tools/smoke_test.py --port "$PORT" --model "$SERVED_NAME" 2>&1 | tee "$logfile"
      ;;
    stop)
      if systemctl --user is-active --quiet dsv41-1214-hyperflare.service 2>/dev/null; then
        systemctl --user stop dsv41-1214-hyperflare.service
      else
        ./stop.sh
      fi
      ;;
    *)
      die "unknown step '$step' (expected: preflight|flare|recipes|download|exl3|convert|stage|export|autostart|start|smoke|stop)"
      ;;
  esac
}

case "${1:-}" in
  --status) emit_status ;;
  --doctor) run_doctor ;;
  --step)
    shift
    [[ -n "${1:-}" ]] || die "--step requires a phase name"
    run_step "$@"
    ;;
  --all)
    shift
    exec ./deploy.sh "$@"
    ;;
  -h|--help|"")
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    ;;
  *)
    die "unknown argument: $1 (try --help)"
    ;;
esac
