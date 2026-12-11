---
created: '2026-12-04'
modified: '2026-12-04'
tags:
  - homelab
  - llm-serving
  - qwen4
status: snapshot
type: inventory
---

# Qwen4 — Inventory (2026-12-04)

A snapshot of the Mac Studio's local LLM serving setup on 2026-12-04 at 12:30, taken before the [[Qwen4 - Experiment Plan|Qwen4 experiment]]. Background: [[Qwen benchmark - Qwen4 on oMLX 0.8.5]] and [[Two Agents, One Qwen - Batching vs MTP on a Mac Studio]].

## Hardware

| Item | Value |
|---|---|
| Host | `macstudio.local`, Mac16,9, Apple M4 Max |
| Memory | 128 GB unified. The Metal working-set limit is about 107.5 GiB (`iogpu.wired_limit_mb` = 0, the default) |
| Disk | 1.8 TB, 873 GB free |

## Production serving (what OpenClaw uses today)

| Item | Value |
|---|---|
| Server | oMLX **0.8.4**, launchd `com.homelab.omlx`, `127.0.0.1:8002` |
| Model | Qwen3.8 Flash-Next oQ4e-mtp (n-gram table on SSD, MTP on) |
| Batching | `--max-concurrent-requests 4` |
| Caches | paged SSD cache 100 GB, hot cache 4 GB |
| Home | `~/.local/share/llm-serving-trial/omlx-084/prod/` (models, state, cache, logs) |
| Memory | about 81 GiB wired at peak under the benchmark |

## Qwen4 assets

| Item | Value |
|---|---|
| Checkpoint | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @ `1818a053e7`, 33 GB on disk, in `omlx-085/models/` |
| Runtime | oMLX **0.8.5** built from source with custom kernels, in `omlx-085/venv` (mlx 0.32.5, mlx-vlm 0.8.1). Not running |
| Required settings | `trust_remote_code: true` (the tokenizer ships as code). The first overnight run on 2026-12-04 failed to load without it, and the 11:55 rerun passed |
| Memory | about 28 GiB wired with the n-gram table on SSD, 40 GiB with it in memory |
| Harness | `omlx-085/nightly.sh` (stops prod, runs the configurations, restores prod), `omlx-084/bench.py`, `summarize.py` |

## Other engines

| Engine | State | Qwen4? |
|---|---|---|
| MTPLX | venv in `llm-serving-trial/mtplx/`, launchd plist present but not loaded | No Qwen4 pack published yet. A Hugging Face search on 2026-12-04 found packs only for Qwen3.5/3.6 |
| Ollama | 0.40.20 via Homebrew, launchd `com.homelab.ollama` disabled, not running | No Qwen4 pulled. Local models: `qwen3.8-flash-next`, `gemma4`, `laya`, `nomic-embed-text` |

## OpenClaw

| Item | Value |
|---|---|
| Version | runtime `2026.11.5`, gateway running, plus the macOS app |
| Agents | `main` (HomeLab), `general` (OpenClaw), MozzyBot (Discord, restricted tools) |
| Primary model | `omlx-macstudio/Qwen3.8-Flash-Next-oQ4e-mtp`, `openai-completions` API at `:8002/v1`, 64K context window, `reasoning: true`, session-affinity headers on |
| Fallbacks | `main`: gpt-6.1-sol → claude-opus-5-5. Defaults: claude-opus-5-5 |
| Other models | compaction on claude-sonnet-5-5. Utility model `ollama-pve/qwen3.5:9b` (on the PVE box) |
| Config | `~/.openclaw/openclaw.json`, with many `.bak-*` snapshots alongside |

Hermes is also on `:8002` (gateway and dashboard running). It's out of scope for this experiment, but any prod downtime takes it offline too.

## Results already in hand (single screening run, 2026-12-04 rerun)

| | Qwen3.8 prod (0.8.4) | Qwen4 SSD (0.8.5) | Qwen4 resident (0.8.5) |
|---|---:|---:|---:|
| Cold prefill tok/s | 804 | 1573 | 1611 |
| Decode tok/s, short / 32K | 98 / 67 | 155 / 113 | 165 / 120 |
| Exact checks (of 8) | 8 | 7 | 7 |
| C1 → C4 tok/s, warm shared prefix | 49 → 82 | 89 → 144 | 90 → 145 |
| Peak wired GiB | 81 | 28 | 40 |

**What this doesn't tell us:** MTP was on in every row, so its contribution isn't isolated. There was no C8, no thinking-on run, and no real OpenClaw traffic. It's one repetition, and one exact check regressed without explanation. The experiment plan addresses these gaps.

## Constraints that shape the experiment

- **Prod and Qwen4 can't share the GPU.** 81 + 40 GiB is over the 107.5 GiB limit. Every Qwen4 test window takes OpenClaw and Hermes offline, unless prod moves to Qwen4 first (about 28–40 GiB), which would leave room for a second test server.
- The vault syncs to GitHub on its own through Obsidian Git. Raw run data stays in `~/.local/share/llm-serving-trial/`, and only summaries come here.
