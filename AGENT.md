# AGENT.md — AI-Agent Deployment Runbook (SAVAGENIGHTS 3.0bpw Hyperflare TP=2 on 2× DGX Spark GB10)

Use this runbook when directing an AI coding agent (Claude Code, Antigravity, Gemini CLI, Codex, etc.) to compile, export, and deploy **DeepSeek-V4.1-Flash-1214 (All-40-Layer EXL3 3.0bpw + 4-bit MTP + Unlocked Sampling + BF16 Vision)** on **NVIDIA Hyperflare (`TP=2`)** across two NVIDIA DGX Spark (`GB10`, `sm_121`, `aarch64`, 128 GB UMA each) nodes linked via 200G ConnectX-7 RoCE.

> **Prompt to hand your agent:**
> *"Read `AGENT.md` in this repo and deploy SAVAGENIGHTS DeepSeek-V4.1-Flash-1214 (3.0bpw Hyperflare TP=2) across our two DGX Sparks using `./agent-deploy.sh`. Report back with the `flare inspect` card, smoke-test results (`temp=0.01` + BF16 vision), and `MemAvailable` per Spark."*

---

## Hard Safety Rules (Do Not Violate)

1. **Unified memory floor:** Each DGX Spark shares `121.6 GiB` between CPU and GPU. Exhausting RAM + swap freezes the machine hard (requires physical power cycle).
   - **Serving (`FLARE_MODE=default`):** Keep `FLARE_MEMORY_LIMIT=-3.2G` (`~3.1 GiB` MemAvailable, `1,048,576` KV tokens) and `memguard.sh` enabled on both Sparks (`MEMGUARD_GIB=2.5`, `MEMGUARD_HARD_GIB=1.0`).
   - **Compilation (`scripts/export-core.sh`):** Never run `ignition export` without the true-OOM freeze-guard (`MemAvailable < 128 MiB && SwapFree < 2 GiB` for 10s). Do **not** use a naive `MemAvailable < 256 MiB` kill rule during export — sequential 106 GiB NVMe weight flushes temporarily populate Linux dirty writeback pages while `SwapFree` remains `8+ GiB`.
2. **Never co-reside two 552B/763B models:** Stop any running TensorFold or Flare server on both Sparks before running `convert`, `export`, or `start`.
3. **Do not pull `hyperflare-recipes` past `36505f3` blindly:** Pinned commit `36505f3` + `patches/hyperflare-recipes-36505f3-gb10-3bpw.patch` + `tools/patch_ignition_gb10.py` are verified end-to-end on GB10 (`sm_121`). Changing recipe code mid-build invalidates cached SM121 `b12x` tuning (~81 min) and compiled forwards (~36 min).
4. **Never copy private signing keys:** Only sync the public verification profile `~/.config/flare/development-publisher.json` to the worker Spark. Never copy `development-signing-key.pem`.
5. **Telemetry off & no secrets:** Keep `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, and `VLLM_NO_USAGE_STATS=1` set in all commands.

---

## Step-by-Step Agent Loop

Run all commands on the **primary DGX Spark (rank 0 / head)** inside the repository root.

### 1. Inspect Current Cluster State (Read-Only)
```bash
./agent-deploy.sh --status
```
If `scripts/local.sh` does not exist yet (`next_step == "init"`), initialize it with the secondary Spark's 200G DAC SSH target:
```bash
./agent-deploy.sh --init <user>@<secondary-200g-ip>
```
> **Tip:** If you already converted the 47 shards with `savagenights-llabs-deepseek-v4.1-flash-1214-2x-gb10-tp2--4-bit-`, add `CONVERTED_DIR=/path/to/converted` to `scripts/local.sh` to skip the `exl3` and `convert` phases completely.

### 2. Execute Phases in Order (Idempotent & Resumable)

| Order | Command | Typical Wall Time | What It Does & Gate |
|------:|---------|-------------------|---------------------|
| 1 | `./agent-deploy.sh --step preflight` | ~3s | Verifies GB10 GPUs, passwordless SSH, 200G CX7 RoCE links, disk, and `MemAvailable` on both Sparks. |
| 2 | `./agent-deploy.sh --step flare` | ~10s | Verifies or installs the native `flare` CLI on both Sparks. |
| 3 | `./agent-deploy.sh --step recipes` | ~2–4 min | Clones pinned `hyperflare-recipes @ 36505f3`, builds `.venv`, applies `patches/hyperflare-recipes-36505f3-gb10-3bpw.patch` and `tools/patch_ignition_gb10.py`, and verifies identical SHA-256 across both Sparks. |
| 4 | `./agent-deploy.sh --step download` | 0–35 min | SHA-256 verifies & downloads PixelML-1214 3.0bpw (67 files) and Base 1214 FP8 Engram shards 47–48 (4 files). |
| 5 | `./agent-deploy.sh --step exl3` | ~2 min (0s if skipped) | Builds `turboderp-org/exllamav3 @ 5be88657` (`sm_121a`) for EXL3 conversion. |
| 6 | `./agent-deploy.sh --step convert` | ~45 min (0s if cached) | Preserves all 184,320 3.0bpw routed-expert EXL3 tensors byte-for-byte; converts 622 backbone non-routed + 4-bit EXL3 `mtp.{0,1,2}`. |
| 7 | `./agent-deploy.sh --step stage` | ~5s | Creates zero-copy 48-shard unified checkpoint in `./flare-src` (`192,495` tensors, `422.05 GB`). |
| 8 | `./agent-deploy.sh --step export` | ~5–6h cold / ~3h warm | Runs 2-Spark `ignition export` + `ignition join` (`110` CUDA graphs, SM121 `b12x` autotune, unlocked sampling, BF16 vision) and syncs public `development-publisher.json` to worker. |
| 9 | `./agent-deploy.sh --step autostart` | ~2s | Enables `Linger=yes`, disables conflicting `dsv41*.service`, installs & enables `dsv41-1214-hyperflare.service`. |
| 10 | `./agent-deploy.sh --step start` | ~3.5 min 1st boot / **17s** warm | First boot distributes rank 1 blobs over 200G CX7; warm boots load `106.9 GiB/rank` in `9.5s` and go live in `17.2s`. |
| 11 | `./agent-deploy.sh --step smoke` | ~10s | Verifies `/health`, `/v1/models` unlocked ranges, `temperature=0.01` arithmetic (`347 * 829 = 287663`), BF16 Vision red PNG, and streaming tok/s. |

---

## Troubleshooting & Recovery Hints

- **Do NOT run `pkill -f "bin/ignition"` inside an inline SSH script** containing `bin/ignition` — it will kill its own wrapper shell.
- **Benign Triton warnings during compile:** `W... triton_kernel_wrap.py:1230` log lines during `Compile model forwards` are expected and non-fatal.
- **`memguard` tripped on startup:** Verify `FLARE_MEMORY_LIMIT=-3.2G` for `FLARE_MODE=default` (`~3.1 GiB` MemAvailable, safely above `MEMGUARD_GIB=2.5`). For `FLARE_MODE=resident-scales` (`2.9 GiB/rank` RAM scales), lower `MEMGUARD_GIB=1.2` and use `FLARE_MEMORY_LIMIT=-1.6G`.
- **Re-running an interrupted export:** SM121 `b12x` tuning (`~/.cache/flare/kernels/b12x`), Triton cubins, and frozen compiled forwards (`~/.cache/flare/kernels/forwards`) persist across runs — simply re-run `./agent-deploy.sh --step export`.
