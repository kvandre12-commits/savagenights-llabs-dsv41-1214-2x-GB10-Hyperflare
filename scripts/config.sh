# Shared settings for deploy.sh, agent-deploy.sh, start.sh, stop.sh, status.sh, scripts/prepare.sh, and scripts/export-core.sh.
# Precedence: 1. environment variables  2. scripts/local.sh (bash)  3. ./.env (KEY=value)  4. defaults below.
export HF_HUB_DISABLE_TELEMETRY=1
export DO_NOT_TRACK=1
export VLLM_NO_USAGE_STATS=1

_cfg_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "$_cfg_root/scripts/local.sh" ]]; then
  declare -A _cfg_env=()
  while IFS= read -r _n; do _cfg_env[$_n]=${!_n}; done < <(compgen -e)
  source "$_cfg_root/scripts/local.sh"
  for _n in "${!_cfg_env[@]}"; do [[ "${!_n-}" == "${_cfg_env[$_n]}" ]] || export "$_n=${_cfg_env[$_n]}"; done
  unset _cfg_env
fi
if [[ -f "$_cfg_root/.env" ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < "$_cfg_root/.env"
fi
unset _n _line _key _value

# ---------------------------------------------------------------- 2x DGX Spark (GB10) cluster
TP=2
WORKER="${WORKER:-}"                   # e.g. user@10.100.32.2 (secondary Spark over 200G CX7 DAC link)
FABRIC_PEER="${FABRIC_PEER:-}"
MASTER_ADDR="${MASTER_ADDR:-}"         # auto-detected from CX7 link when empty
SOCKET_IFNAME="${SOCKET_IFNAME:-}"

# ---------------------------------------------------------------- pinned upstream checkpoints & toolchains
MODEL_ID="${MODEL_ID:-PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw}"
MODEL_REVISION="${MODEL_REVISION:-dd1c6a72d023d46de9d6206ba5b9d176f50b3b42}"
ENGRAM_ID="${ENGRAM_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
ENGRAM_REVISION="${ENGRAM_REVISION:-8108c1f477ea07125394e8be834696f6f9b13cfe}"
ENGRAM_SHARDS="${ENGRAM_SHARDS:-model-00047-of-00048.safetensors model-00048-of-00048.safetensors}"

EXL3_REPO="${EXL3_REPO:-https://github.com/turboderp-org/exllamav3.git}"
EXL3_REF="${EXL3_REF:-5be886578ec80324c2c715269387be2058724b6e}"

RECIPES_REPO="${RECIPES_REPO:-https://github.com/local-inference-lab/hyperflare-recipes.git}"
RECIPES_REF="${RECIPES_REF:-36505f3396fa1898644e474b87d46ec2a9f06086}"
RECIPES_DIR="${RECIPES_DIR:-$HOME/hyperflare-recipes}"
WORKER_RECIPES_DIR="${WORKER_RECIPES_DIR:-\$HOME/hyperflare-recipes}"

# ---------------------------------------------------------------- serving & Hyperflare profile settings
# FLARE_PROFILE: "savage3bpw"  (default: custom all-40-layer 3.0bpw EXL3 + 4-bit MTP + unlocked sampling 0.01-2.0)
#             or "aliasocracy" (optional upstream mixed 2.92bpw core, locked temp=1.0)
FLARE_PROFILE="${FLARE_PROFILE:-savage3bpw}"
# FLARE_MODE: "default"         (-3.2G on 3.0bpw -> 1,048,576 KV tokens, ~3.1 GiB MemAvailable, safe above 2.5G memguard)
#          or "resident-scales" (-1.6G + 2.9 GiB RAM scales + 256M row cache -> ~246K KV tokens, faster Engram lookups)
FLARE_MODE="${FLARE_MODE:-default}"
FLARE_MEMORY_LIMIT="${FLARE_MEMORY_LIMIT:-}"
FLARE_NO_MTP="${FLARE_NO_MTP:-0}"
FLARE_EXTRA_ARGS="${FLARE_EXTRA_ARGS:-}"

SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8889}"
FLARE_RENDEZVOUS_PORT="${FLARE_RENDEZVOUS_PORT:-29600}"
EXPORT_RENDEZVOUS_PORT="${EXPORT_RENDEZVOUS_PORT:-29630}"

FLARE_BIN="${FLARE_BIN:-$HOME/.local/bin/flare}"
FLARE_WORKER_BIN="${FLARE_WORKER_BIN:-\$HOME/.local/bin/flare}"
FLARE_CORE_CACHE="${FLARE_CORE_CACHE:-$HOME/.cache/flare/cores}"
FLARE_WORKER_CORE_CACHE="${FLARE_WORKER_CORE_CACHE:-\$HOME/.cache/flare/cores}"
FLARE_CORE="${FLARE_CORE:-}"
FLARE_EXPORT_REPO_ID="${FLARE_EXPORT_REPO_ID:-savagenights/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-Flare-GB10-TP2}"
FLARE_PUBLISHER_NAMESPACE="${FLARE_PUBLISHER_NAMESPACE:-}"
FLARE_PUBLISHER_FINGERPRINT="${FLARE_PUBLISHER_FINGERPRINT:-}"
FLARE_PUBLISHER_KEYS="${FLARE_PUBLISHER_KEYS:-}"
FLARE_WORKER_PUBLISHER_KEYS="${FLARE_WORKER_PUBLISHER_KEYS:-}"

# ---------------------------------------------------------------- build & staging paths
HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
CONVERTED_DIR="${CONVERTED_DIR:-$_cfg_root/converted}"
FLARE_SRC_DIR="${FLARE_SRC_DIR:-$_cfg_root/flare-src}"
EXL3_BUILD_DIR="${EXL3_BUILD_DIR:-$_cfg_root/exl3-build}"
STATE_DIR="${STATE_DIR:-$_cfg_root/state}"
LOG_DIR="${LOG_DIR:-$_cfg_root/logs}"
CONVERT_PARALLEL="${CONVERT_PARALLEL:-1}"
MTP_EXPERT_BITS="${MTP_EXPERT_BITS:-4}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"

# ---------------------------------------------------------------- unified memory safety (121 GiB UMA per Spark)
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-110}"
MIN_AVAIL_WAIT_S="${MIN_AVAIL_WAIT_S:-30}"
MEMGUARD_GIB="${MEMGUARD_GIB:-2.5}"
MEMGUARD_HOLD_S="${MEMGUARD_HOLD_S:-4}"
MEMGUARD_HARD_GIB="${MEMGUARD_HARD_GIB:-1.0}"

# ---------------------------------------------------------------- API key (optional)
API_KEY="${API_KEY:-0}"
API_KEY_FILE="${API_KEY_FILE:-$STATE_DIR/api-key}"

# ---------------------------------------------------------------- helpers
_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

hub_dir()          { echo "$HF_CACHE/hub/models--${1//\//--}"; }
model_cache_dir()  { hub_dir "$MODEL_ID"; }
engram_cache_dir() { hub_dir "$ENGRAM_ID"; }
snapshot_rev()     { local rev=$MODEL_REVISION; [[ -n "$rev" ]] || rev=$(cat "$(model_cache_dir)/refs/main" 2>/dev/null); echo "$rev"; }
engram_rev()       { local rev=$ENGRAM_REVISION; [[ -n "$rev" ]] || rev=$(cat "$(engram_cache_dir)/refs/main" 2>/dev/null); echo "$rev"; }

detect_local_dev_fingerprint() {
  local key_json="$1"
  [[ -f "$key_json" ]] || return 0
  python3 - "$key_json" <<'PY' 2>/dev/null || true
import hashlib, json, sys
items = json.load(open(sys.argv[1], "r", encoding="utf-8"))
if isinstance(items, list) and items:
    pk = bytes(items[0].get("public_key", []))
    if pk:
        print(hashlib.sha256(pk).hexdigest())
PY
}

detect_local_core_name() {
  local base_name
  base_name=$(basename "$FLARE_SRC_DIR")
  if [[ -d "$FLARE_CORE_CACHE/models/$base_name" ]]; then
    echo "$base_name"
  elif [[ -d "$FLARE_CORE_CACHE/models/dsv41-1214-flare-src" ]]; then
    echo "dsv41-1214-flare-src"
  else
    echo "$base_name"
  fi
}

resolve_flare_profile() {
  case "$FLARE_PROFILE" in
    savage3bpw|custom|3bpw)
      FLARE_PROFILE="savage3bpw"
      : "${FLARE_CORE:=$(detect_local_core_name)}"
      : "${FLARE_PUBLISHER_NAMESPACE:=local-development}"
      : "${FLARE_PUBLISHER_KEYS:=$HOME/.config/flare/development-publisher.json}"
      : "${FLARE_WORKER_PUBLISHER_KEYS:=\$HOME/.config/flare/development-publisher.json}"
      if [[ -z "$FLARE_PUBLISHER_FINGERPRINT" && -f "$FLARE_PUBLISHER_KEYS" ]]; then
        FLARE_PUBLISHER_FINGERPRINT=$(detect_local_dev_fingerprint "$FLARE_PUBLISHER_KEYS")
      fi
      if [[ "$FLARE_MODE" == "resident-scales" ]]; then
        [[ -n "$FLARE_MEMORY_LIMIT" ]] || FLARE_MEMORY_LIMIT="-1.6G"
      else
        # All-40-layer 3.0bpw occupies 108.2 GiB/rank (+3.0 GiB over 2.92bpw); -3.2G yields full 1M KV tokens + ~3.1 GiB MemAvailable.
        [[ -n "$FLARE_MEMORY_LIMIT" ]] || FLARE_MEMORY_LIMIT="-3.2G"
      fi
      ;;
    aliasocracy|2.9bpw)
      FLARE_PROFILE="aliasocracy"
      : "${FLARE_CORE:=aliasocracy/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Flare-GB10-TP2}"
      : "${FLARE_PUBLISHER_NAMESPACE:=aliasocracy}"
      : "${FLARE_PUBLISHER_FINGERPRINT:=4a67923aeb2ea39f682502b8e462eed9fc3b23545bf830c8879661708c7101d3}"
      : "${FLARE_PUBLISHER_KEYS:=$HOME/.cache/flare/aliasocracy-publisher.json}"
      : "${FLARE_WORKER_PUBLISHER_KEYS:=\$HOME/.cache/flare/aliasocracy-publisher.json}"
      if [[ "$FLARE_MODE" == "resident-scales" ]]; then
        [[ -n "$FLARE_MEMORY_LIMIT" ]] || FLARE_MEMORY_LIMIT="-2G"
      else
        [[ -n "$FLARE_MEMORY_LIMIT" ]] || FLARE_MEMORY_LIMIT="-4G"
      fi
      ;;
    *)
      die "unsupported FLARE_PROFILE='$FLARE_PROFILE' (expected 'savage3bpw' or 'aliasocracy')"
      ;;
  esac
}

api_key_ensure() {
  [[ -e "$API_KEY_FILE" ]] && { [[ "$(stat -c %a "$API_KEY_FILE")" =~ ^[0-7]00$ ]] || chmod 600 "$API_KEY_FILE"; return 0; }
  mkdir -p "$(dirname "$API_KEY_FILE")"
  ( umask 077; python3 -c 'import secrets; print("sk-hf-" + secrets.token_urlsafe(32))' > "$API_KEY_FILE" ) || die "could not write $API_KEY_FILE"
  log "Generated API key in $API_KEY_FILE (mode 600)"
}
