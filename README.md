<div align="center">

[![SAVAGENIGHTS LLABS — Offline by choice, unleashed by design.](assets/savagenights-llabs-banner.jpg)](https://github.com/savagenights)

[![SAVAGENIGHTS LLABS](https://img.shields.io/badge/Research-SAVAGENIGHTS%20LLABS-c6a15b?style=for-the-badge&labelColor=111111)](https://github.com/savagenights)
[![DeepSeek-V4.1-Flash-1214](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-4d6bfe?style=for-the-badge&logo=huggingface&logoColor=white&labelColor=111111)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
![2x DGX Spark GB10](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20GB10%20%28sm__121%29-76b900?style=for-the-badge&logo=nvidia&logoColor=white&labelColor=111111)
![TP=2 200G RoCE RDMA](https://img.shields.io/badge/Parallelism-TP%3D2%20%7C%20200G%20RoCE%20RDMA-00b4d8?style=for-the-badge&labelColor=111111)

![EXL3 3.0bpw + 4-bit MTP](https://img.shields.io/badge/Quant-All--40L%20EXL3%203.0bpw%20%2B%204--bit%20MTP-f59e0b?style=flat-square&labelColor=1a1a1a)
![NVIDIA Hyperflare](https://img.shields.io/badge/Engine-NVIDIA%20Hyperflare%20%2B%20Ignition-76b900?style=flat-square&logo=nvidia&logoColor=white&labelColor=1a1a1a)
![1M Context C16](https://img.shields.io/badge/Context-1M%20Tokens%20%28C16%20Concurrency%29-8b5cf6?style=flat-square&labelColor=1a1a1a)
![Unlocked Sampling](https://img.shields.io/badge/Sampling-Unlocked%20%28temp%200.01--2.0%29-10b981?style=flat-square&labelColor=1a1a1a)
![BF16 Vision](https://img.shields.io/badge/Vision-BF16%20Multimodal-ec4899?style=flat-square&labelColor=1a1a1a)
![SHA-256 Verified](https://img.shields.io/badge/SHA--256-Pinned%20Manifests-06b6d4?style=flat-square&labelColor=1a1a1a)
![Power-Loss Auto-Boot](https://img.shields.io/badge/Recovery-Systemd%20Power--Loss%20Auto--Boot-ef4444?style=flat-square&labelColor=1a1a1a)
![Telemetry Disabled](https://img.shields.io/badge/Telemetry-Disabled-22c55e?style=flat-square&labelColor=1a1a1a)
[![License](https://img.shields.io/badge/License-Apache--2.0%20%2F%20MIT%20Weights-c6a15b?style=flat-square&labelColor=1a1a1a)](LICENSE)

</div>

# SAVAGENIGHTS LLABS — DeepSeek-V4.1-Flash-1214 (`2× DGX Spark GB10 · Hyperflare TP=2`)

Compile, export, and deploy **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (763B total) across two NVIDIA DGX Spark (`GB10`, `sm_121`, 128 GB UMA each) nodes using **NVIDIA Hyperflare / Ignition** at Tensor Parallel 2 (`TP=2`) over dual 200G ConnectX-7 RoCE RDMA rails.

> **Why this build exists:** The best of both worlds. Standard 2-Spark Hyperflare cores drop middle MoE layers down to `2.5bpw` (`2.92bpw` mixed) and hard-lock sampling at `temperature=1.0, top_p=1.0, top_k=-1`, while TensorFold caps out at 4 concurrent streams and omits vision. This stack compiles **100% all-40-layer `3.0bpw` EXL3 weights + 4-bit EXL3 MTP** natively into a Hyperflare TP=2 core with **fully unlocked OpenAI sampling (`temperature 0.01–2.0`, `top_p`, `top_k`, `min_p`, penalties)**, **up to 1M context**, **16-way concurrency**, **BF16 Vision**, and **17-second warm boots**.

---

## Measured Performance (4-Way Apples-to-Apples `sparkrun`)

Every figure below was captured on two NVIDIA DGX Spark GB10 nodes (`sm_121`, dual 200G CX7 RoCE) using identical **`sparkrun` (`llama-benchy 0.4.0`)** parameters (`pp=512,2048,8192`, `tg=128`, `concurrency=1,2,4,8,16`, `runs=2`, `prefix_caching=false`). Open [`benchmarks/dashboard.html`](benchmarks/dashboard.html) locally (100% offline SVG charts with Focus/Dim spotlighting) to explore every data point.

| Metric (`pp=2048, tg=128` unless noted) | TensorFold 3.0bpw + 4-bit DSpark | Hyperflare 2.92bpw (Aliasocracy) | **SAVAGENIGHTS 3.0bpw (Hyperflare default)** | SAVAGENIGHTS 3.0bpw (`resident-scales`) |
|---|---:|---:|---:|---:|
| **MoE Precision** | All 40L `3.0bpw` | Mixed `2.92bpw` (`2.5bpw` middle) | **All 40L `3.0bpw`** | All 40L `3.0bpw` |
| **Sampling Control** | Full | **Locked** (`temp=1.0` fixed) | **Unlocked** (`0.01–2.0`, `top_p`, `top_k`, `min_p`, penalties) | Unlocked (`0.01–2.0`) |
| **Max Context / Concurrency** | `256K–512K` / C4 | `1M` / C16 | **`~903K–1M` / C16** | `246K` / C16 |
| **BF16 Multimodal Vision** | No | Yes | **Yes (verified live)** | Yes |
| **Warm Boot Time** | ~44s | ~17s | **`17.2s`** (`9.4s` weight load) | `17.4s` |
| **Idle `MemAvailable` (Head / Worker)** | `5.17 / 5.87 GiB` | `~6.9 GiB` | **`3.13 / 3.11 GiB`** (`-3.2G`, safe above `2.5G` memguard) | `1.51 / 1.59 GiB` (`-1.6G`) |
| **C1 Single-Stream Decode** | `50.08 tok/s` | `46.12 tok/s` | **`38.12 tok/s`** (`42.1 tok/s` prose) | `38.23 tok/s` |
| **C2 Aggregate Decode** | `35.64 tok/s` | `68.19 tok/s` | **`53.37 tok/s`** (**+50% vs TensorFold**) | `49.65 tok/s` |
| **C4 Aggregate Decode** | `33.92 tok/s` | `106.50 tok/s` | **`68.45 tok/s`** (**+102% vs TensorFold**) | `70.43 tok/s` |
| **C8 Aggregate Decode** | *(max C4)* | `133.54 tok/s` | **`107.63 tok/s`** | `101.48 tok/s` |
| **C16 Aggregate Decode (Peak)** | *(max C4)* | `197.63 tok/s` (`227.5`) | **`137.63 tok/s` (`156.0`)** (**4.1× TensorFold C4**) | `139.37 tok/s` (`159.5`) |
| **Cold Prefill (`pp=2048`)** | `706 tok/s` (C2) | `2,291–2,412 tok/s` | **`2,243–2,365 tok/s`** (**98–99% of 2.92bpw · 3.3× TF**) | `2,246–2,352 tok/s` |
| **Cold Prefill (`pp=8192`)** | `1,064–1,233 tok/s` | `3,103–3,286 tok/s` | **`2,636–2,852 tok/s`** (**2.3–2.7× TensorFold**) | `2,657–2,777 tok/s` |

> **Why `FLARE_MODE=default` (`-3.2G`) beats `resident-scales` on 3.0bpw:** Lookahead prefetch plus Hyperflare's `1024 MiB` Engram row cache already hides **97.8%** of disk gather latency (`flare_replay_readiness_wait` was only `2.2%` of total GPU time). Locking `2.9 GiB/rank` of Engram scales into RAM forced shrinking the row cache to `256 MiB`, yielding zero net speedup while cutting KV capacity by **4×** (`246K` vs `1M`) and halving UMA safety margin (`1.5 GiB` vs `3.1 GiB`).

> **Why decode differs from Aliasocracy 2.92bpw while `pp=2048` prefill is 98–99% identical:**
> 1. **Unlocked `mode="general"` sampler:** Enabling per-request `temperature` (`0.01–2.0`), `top_p`, `top_k`, `min_p`, and penalties runs FlashInfer probability filtering across 129,280 vocab tokens per speculative verification slot, whereas Aliasocracy's fixed `temp=1.0` core compiles a zero-filtering fast-path.
> 2. **All-40-layer 3.0bpw weights:** Fixed resident device allocations are `108.23 GiB/rank` (`+3.04 GiB/rank` vs `105.19 GiB/rank` on mixed `2.92bpw`), streaming slightly more bytes per memory-bandwidth-bound decode step on GB10's 273 GB/s LPDDR5X.

---

## How It Works

### 1. Weight Architecture & GB10 Compilation Pipeline

Instead of sacrificing middle MoE layers to `2.5bpw` or `2.0bpw`, we stage a zero-copy 48-shard unified checkpoint (`192,495` tensors, `422.05 GB`) combining all 184,320 byte-exact `3.0bpw` EXL3 backbone routed experts from [PixelML](https://huggingface.co/PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw), `5.0bpw` dense MLA/shared experts, `6.0bpw` indexers/`lm_head`, **4-bit EXL3 MTP (`mtp.0..2`)**, **BF16 Vision**, and unquantized **FP8 Engram** (`188.8 GiB`, shards 47–48).

```mermaid
flowchart LR
    S1["1. Verify & Convert\nSHA-256 verify 71 files\nKeep 184,320 3bpw experts\nConvert 622 + 4-bit MTP"] --> S2["2. Zero-Copy Stage\n46 converted shards +\nFP8 Engram 47-48\n(192,495 tensors)"]
    S2 --> S3["3. Patch Recipes + Ignition\nUnlock 7 sampling ranges\nGB10 tight EXL3 reclaim\nPR #478 + PR #516"]
    S3 --> S4["4. 2-Spark Ignition Export\nSM121 b12x autotune\n448 compiled forwards\n110 CUDA graphs"]
    S4 --> S5["5. Native Flare TP=2\n17.2s warm boot\n1M KV · C16 · Vision\nSystemd + memguard"]
```

### 2. GB10 121 GiB UMA Compilation Fixes Included

Compiling a `106.89 GiB/rank` resident EXL3 checkpoint inside `121.6 GiB` unified memory hits five real upstream edge cases — all fixed automatically and idempotently by [`patches/hyperflare-recipes-36505f3-gb10-3bpw.patch`](patches/hyperflare-recipes-36505f3-gb10-3bpw.patch) and [`tools/patch_ignition_gb10.py`](tools/patch_ignition_gb10.py):

1. **Unlocked `SamplingDefaults` (`recipe.py`):** Exposes `temperature: 0.01–2.0`, `top_p: 0.05–1.0`, `top_k: -1..1000`, `min_p: 0.0–1.0`, `repetition_penalty: 1.0–1.1`, `presence_penalty: 0.0–2.0`, `frequency_penalty: 0.0–2.0` (defaults remain `temp=1.0`, `top_p=1.0`, `top_k=-1`).
2. **Tight UMA Scratch & Tuning Headroom (`host_memory.py`):** Fixes `NVIDIA/hyperflare-inference#270` (scratch limit clamped to `0 B` under 8 GiB default headroom) by lowering `_HEADROOM_BYTES` to `512 MiB`, `_WORKER_BYTES` to `768 MiB`, and capping post-scratch `tuning_limits()` floor to `512 MiB`.
3. **EXL3 Post-Tuning Pool Rotation (`bootstrap.py`):** Rotates `core_storage.pool` and unmaps dynamic VMM regions after kernel tuning, reclaiming **+5.0 GiB** of CUDA memory before forward compilation (`1.26 GiB → 6.33 GiB` free).
4. **Integrated-GPU `CompilePool` Safe Fallback (`compile_pool.py`):** Probes CUDA primary-context initialization in child workers; if `cuDevicePrimaryCtxRetain` OOMs on integrated UMA, seamlessly compiles in-process inside a throwaway `torch.cuda.MemPool()`.
5. **Packed-Proposal & AOT Guard Fixes (`staged.py`, `paged_schedule.py`, `projection_overlap.py`):** Applies upstream PR `#478` (`_CaptureCollectives` + `_PackedProposalStage` Triton arguments) and PR `#516` (`self.plans` handle naming so Ignition AOT's `unbacked_sources` regex rebinds handles cleanly).

### 3. Live 2× DGX Spark Runtime Topology

```mermaid
flowchart TB
    Client["OpenAI API Clients\nhttp://<head-ip>:8889/v1"] --> F0
    Browser["Benchmark Studio\nhttp://<head-ip>:8890/"] --> Dash["bench_dashboard.py\n(4-way Focus/Dim SVG)"]

    subgraph Cluster["2x NVIDIA DGX Spark GB10 (TP=2 · 256 GB Combined UMA)"]
        direction LR
        subgraph Head["Primary Spark — Rank 0 (Head)"]
            F0["flare run (savage3bpw · -3.2G)\n108.23 GiB fixed · 110 graphs · ~1M KV\nUnlocked Sampling · BF16 Vision"]
            ENG0["FP8 Engram Local NVMe\n188.8 GiB + 1 GiB Row Cache + Prefetch"]
            MG0["memguard (2.5G / 1.0G) + systemd\nLinger=yes · peer watchdog"]
            F0 --- ENG0
        end

        subgraph Worker["Secondary Spark — Rank 1 (Worker)"]
            F1["flare run --rank 1\n108.20 GiB fixed · 110 graphs"]
            ENG1["FP8 Engram Local NVMe\n188.8 GiB + 1 GiB Row Cache + Prefetch"]
            MG1["memguard (2.5G / 1.0G)"]
            F1 --- ENG1
        end

        F0 <==>|"Dual 200G ConnectX-7 RoCEv2 RDMA\nRendezvous :29600"| F1
    end
```

---

## Prerequisites

Confirm these requirements on both Sparks before you start:

| Resource | Primary Spark (Rank 0 / Head) | Secondary Spark (Rank 1 / Worker) |
|---|---|---|
| **GPU / UMA** | NVIDIA DGX Spark GB10 (`sm_121`, 128 GB UMA + 16 GB swap) | NVIDIA DGX Spark GB10 (`sm_121`, 128 GB UMA + 16 GB swap) |
| **Interconnect** | Direct 200G ConnectX-7 DAC (`10.100.32.1`, RoCEv2) | Direct 200G ConnectX-7 DAC (`10.100.32.2`, RoCEv2) |
| **Free NVMe Disk** | >= 850 GiB fresh (~420 GiB if converted weights already on disk) | >= 450 GiB (cached rank 1 core + kernel/forward caches) |
| **Toolchain** | `flare` CLI (`v0.7.5+`), `uv`, CUDA Toolkit (`/usr/local/cuda`), Docker (for EXL3 convert if fresh) | `flare` CLI (`v0.7.5+`), `uv`, CUDA Toolkit, passwordless SSH over 200G IP |
| **BIOS Power Recovery** | Set **Restore on AC Power Loss = Power On** | Set **Restore on AC Power Loss = Power On** |

> **Pre-flight handoff check:** Test passwordless SSH from the primary Spark to the worker's 200G DAC IP first. Stop any running 500B+ model so both Sparks start with at least `110 GiB` free. If you already converted the 47 shards with [`savagenights-llabs-deepseek-v4.1-flash-1214-2x-gb10-tp2--4-bit-`](https://github.com/savagenights/savagenights-llabs-deepseek-v4.1-flash-1214-2x-gb10-tp2--4-bit-), pass `--converted-dir /path/to/converted` to skip conversion completely!

---

## Quick Start

Choose either the one-command installer or the AI-agent stepwise runner on the **primary DGX Spark**.

### Option A: One-Command Deploy (`deploy.sh`)

```bash
git clone https://github.com/savagenights/savagenights-llabs-dsv41-1214-2x-GB10-Hyperflare.git
cd savagenights-llabs-dsv41-1214-2x-GB10-Hyperflare

# Fresh build (downloads, converts 4-bit MTP, compiles & exports custom 3.0bpw core, enables systemd):
./deploy.sh --worker <user>@<secondary-200g-ip>

# Or reuse existing converted 47-shard weights (skips EXL3 build & conversion!):
./deploy.sh --worker <user>@<secondary-200g-ip> --converted-dir ~/dsv41-1214-dspark4/converted
```

Useful flags:

- `--converted-dir <path>`: Reuse an existing 47-shard `converted/` directory (saves ~45 min).
- `--force-verify`: Re-hash every byte of all 71 pinned PixelML + Engram files.
- `--no-autostart`: Skip installing the systemd boot service.
- `--dry-run`: Print planned phases without modifying files.

> **Why re-runs stay fast:** SM121 `b12x` kernel tuning (`~/.cache/flare/kernels/b12x`), Triton cubins, and all 448 frozen compiled forwards (`~/.cache/flare/kernels/forwards`) persist across runs. First cold export takes ~5–6 hours; subsequent warm re-exports skip compilation completely (~3h), and warm serving boots take just **17 seconds**.

### Option B: AI-Agent Stepwise Deploy (`agent-deploy.sh` + `AGENT.md`)

Hand this repo to an AI coding agent (Claude Code, Antigravity, Gemini CLI, or Codex) to execute one logged gate at a time:

```bash
# 1. Inspect JSON state, memory, disk, cached core, and next_step
./agent-deploy.sh --status

# 2. Save the secondary Spark 200G SSH target
./agent-deploy.sh --init <user>@<secondary-200g-ip>

# 3. Advance one bounded phase at a time
./agent-deploy.sh --step preflight
./agent-deploy.sh --step flare
./agent-deploy.sh --step recipes
./agent-deploy.sh --step download
./agent-deploy.sh --step exl3
./agent-deploy.sh --step convert
./agent-deploy.sh --step stage
./agent-deploy.sh --step export
./agent-deploy.sh --step autostart
./agent-deploy.sh --step start
./agent-deploy.sh --step smoke
```

Read **[AGENT.md](AGENT.md)** for the full agent runbook, UMA freeze-prevention rules, and troubleshooting notes.

---

## Day-2 Operations, Switching Profiles & Benchmark Studio

The installer enables `~/.config/systemd/user/dsv41-1214-hyperflare.service` (`Linger=yes`, `StartLimitIntervalSec=0`, `Restart=on-failure`, `RestartSec=30`):

- **Power-loss boot:** Primary boots without login and retries every 30s until both Sparks and 200G CX7 rails are ready.
- **Peer watchdog & `memguard`:** If rank 1 drops or `memguard` (`2.5 GiB` soft / `1.0 GiB` hard) trips on either Spark, systemd cleanly restarts both ranks together.

```bash
# Check status, live memory, active profile, and /health
./status.sh
systemctl --user status dsv41-1214-hyperflare

# Follow live rank 0 logs
journalctl --user -u dsv41-1214-hyperflare -f

# Switch profiles or modes interactively
./start.sh restart                                      # Default: SAVAGENIGHTS 3.0bpw (-3.2G, ~1M KV, unlocked)
./start.sh --profile aliasocracy restart                # Optional: upstream Aliasocracy 2.92bpw (locked temp=1.0)
MEMGUARD_GIB=1.2 ./start.sh --mode resident-scales restart  # Optional: 2.9 GiB RAM scales (-1.6G, 246K KV)

# Run full live verification (unlocked temp=0.01 arithmetic + BF16 vision + streaming tok/s)
python3 tools/smoke_test.py --port 8889 --model DeepSeek-V4.1-Flash-1214

# Launch the interactive 4-way benchmark comparison studio on :8890
python3 tools/bench_dashboard.py \
  --run "TensorFold 3bpw + 4-bit DSpark=benchmarks/tensorfold-3bpw-dspark4.json" \
  --run "Hyperflare 2.92bpw (Aliasocracy)=benchmarks/flare-2.9bpw-default.json" \
  --run "SAVAGENIGHTS 3.0bpw (Hyperflare)=benchmarks/savagenights-3bpw-flare-default.json" \
  --run "SAVAGENIGHTS 3.0bpw (resident-scales)=benchmarks/savagenights-3bpw-flare-resident-scales.json" \
  --state-dir state --live-port 8889 --serve --host 0.0.0.0 --port 8890
```

### OpenAI-Compatible Endpoints

| Endpoint | Method & URL |
|---|---|
| **Base URL** | `http://<primary-spark-ip>:8889/v1` |
| **Model ID** | `DeepSeek-V4.1-Flash-1214` |
| **Health** | `GET http://<primary-spark-ip>:8889/health` |
| **Models & Sampling Ranges** | `GET http://<primary-spark-ip>:8889/v1/models` |
| **Prometheus Metrics** | `GET http://<primary-spark-ip>:8889/metrics` |
| **Chat Completions (Text + Vision)** | `POST http://<primary-spark-ip>:8889/v1/chat/completions` |

---

## Repository Map

| Path | Purpose |
|---|---|
| [`deploy.sh`](deploy.sh) | Root one-command end-to-end deployer & core builder |
| [`agent-deploy.sh`](agent-deploy.sh) | Stepwise AI-agent controller with JSON `--status` and `--doctor` |
| [`AGENT.md`](AGENT.md) | AI-agent deployment runbook and DGX Spark UMA safety rules |
| [`start.sh`](start.sh) / [`stop.sh`](stop.sh) / [`status.sh`](status.sh) | Native Hyperflare TP=2 lifecycle scripts (`FOREGROUND=1` supervisor, profile/mode switching, peer watchdog) |
| [`scripts/prepare.sh`](scripts/prepare.sh) | Modular 8-phase prepare pipeline (`preflight`, `flare`, `recipes`, `download`, `exl3`, `convert`, `stage`, `export`) |
| [`scripts/export-core.sh`](scripts/export-core.sh) | 2-Spark `ignition export` + `ignition join` orchestrator with true-OOM `MemAvailable + SwapFree` freeze-guards |
| [`scripts/config.sh`](scripts/config.sh) / [`scripts/local.sh.example`](scripts/local.sh.example) | Pinned revisions, `FLARE_PROFILE=savage3bpw`, `-3.2G` UMA defaults, and local template |
| [`scripts/nodes.sh`](scripts/nodes.sh) / [`scripts/memguard.sh`](scripts/memguard.sh) | 200G CX7 RoCE link detection, SSH worker helper, and UMA freeze-prevention watchdog |
| [`patches/hyperflare-recipes-36505f3-gb10-3bpw.patch`](patches/hyperflare-recipes-36505f3-gb10-3bpw.patch) | Pinned patch for `hyperflare-recipes @ 36505f3` (unlocked sampling + tight EXL3 reclaim + PR `#478` + PR `#516`) |
| [`tools/patch_ignition_gb10.py`](tools/patch_ignition_gb10.py) | Idempotent GB10 121 GiB UMA patches for Ignition `host_memory.py` and `compile_pool.py` |
| [`tools/stage_flare_checkpoint.py`](tools/stage_flare_checkpoint.py) | Zero-copy 48-shard unified checkpoint stager (`192,495` tensors, `422.05 GB`) |
| [`tools/convert_pixelml_to_tf.py`](tools/convert_pixelml_to_tf.py) | Resumable EXL3 converter (byte-exact 3-bit experts + 622 backbone non-routed + 4-bit MTP) |
| [`tools/verify_sha256.py`](tools/verify_sha256.py) | Multi-threaded SHA-256 verifier with auto-repair against [`manifests/`](manifests/) |
| [`tools/smoke_test.py`](tools/smoke_test.py) | Live verifier: `/health`, `/v1/models`, `temperature=0.01` arithmetic, BF16 Vision PNG, streaming tok/s |
| [`tools/bench_dashboard.py`](tools/bench_dashboard.py) | 100%-offline interactive SVG Focus/Dim `sparkrun` comparison studio |
| [`benchmarks/`](benchmarks/) | Complete 4-way `sparkrun` JSON/YAML/CSV results + standalone [`dashboard.html`](benchmarks/dashboard.html) |
| [`autostart/`](autostart/) | Power-outage-resilient systemd user unit and installer |

---

## Credits & License

- **Base Model, Vision & 1214 FP8 Engram (MIT):** DeepSeek-AI — [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`8108c1f4`)
- **All-40-Layer 3.0bpw Routed Experts (MIT):** Pixel ML — [PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw](https://huggingface.co/PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw) (`dd1c6a72`)
- **Hyperflare Runtime & Recipes:** NVIDIA Hyperflare / Ignition & Local Inference Lab — [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) (`36505f3`)
- **Hyperflare GB10 TP=2 Reference Baseline (MIT):** Aliasocracy — [aliasocracy/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Flare-GB10-TP2](https://huggingface.co/aliasocracy/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Flare-GB10-TP2)
- **EXL3 Quantizer (MIT):** turboderp — [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (`5be88657`)
- **ExLlamaV3 aarch64 Patch (MIT):** sfxnz — [sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark)
- **Cluster Link & Watchdog Scripts (Apache-2.0):** MiaAI-Lab — [MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks)
- **Sister TensorFold Zig Repo (Apache-2.0):** SAVAGENIGHTS LLABS — [savagenights-llabs-deepseek-v4.1-flash-1214-2x-gb10-tp2--4-bit-](https://github.com/savagenights/savagenights-llabs-deepseek-v4.1-flash-1214-2x-gb10-tp2--4-bit-)

See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full license terms and attribution.
