---
created: '2026-12-05'
modified: '2026-12-05'
tags:
  - homelab
  - llm-serving
  - qwen4
  - hermes
  - benchmarks
status: results-in
type: experiment
---

# Qwen4 — Hermes Phases 1–2 (2026-12-05)

Part of [[Qwen4 - Experiment Plan]]. On 2026-12-05 the scope was widened from OpenClaw only: **run the same tests for Hermes, then compare the two agents.** First the serving tests, with Phases 1–4 on Hermes-shaped traffic. Then a combined Phase 5 that runs real tasks through both agents on the winning server.

## Phase 1: Hermes traffic (read-only)

Source: `~/.hermes/state.db`, which holds per-session usage and message timestamps; Hermes doesn't record tokens per request. Script: `qwen4/phase1_hermes.py`. Window: 11 sessions on prod oMLX (`:8002`) since Nov 25, with **1,126 model calls**.

| | Hermes | OpenClaw ([[Qwen4 - Phase 1 OpenClaw traffic]]) |
|---|---|---|
| Interactive prompt per call | **~50K** (p10 46K, p90 53K) | ~21–40K |
| Share of prompt cached | 78% desktop, 88% Discord | high |
| Mean reply | 1,287 tokens desktop (978 thinking); 653 Discord (420 thinking) | ~500 |
| Calls ending in a tool call | 91% | — |
| Overlap, this agent alone | 2 at once 15% of busy time | low |
| Overlap, both agents on prod | 1: 90%, 2: 8.6%, 3: 1.1%, 4: 0.4% | (same) |
| Thinking setting | `reasoning_effort: high` | `medium`, which becomes `high` on Qwen4 |

Hermes sessions are long tool loops whose prompts stay near 50K, close to the 64K window. Overlap is rare for both agents, so **one request at a time is still the main case**.

## Phase 2: Hermes workload

- **Envelope:** `capture_hermes.py` uses Hermes's own offline prompt inspector for the Discord platform. That gives a 19.2K-character system prompt (the latest real one stored is 20.1K) and **19 tools**, about **13.0K tokens** in Qwen4's template, versus ~21.3K for OpenClaw. Desktop sessions use the same tool set; Hermes's inspector doesn't resolve the desktop platform.
- **Jobs** (`make_jobs.py --harness hermes`, saved to `private/jobs-hermes.json`): 4 sessions × 3 questions. s1 and s2 are ~46K tokens, s3 and s4 ~54K. The history is **read_file tool-call turns** whose results are chunks of public oMLX docs and source, which is how real Hermes sessions look. The questions are the same three as OpenClaw's, reworded to refer to "the files you read", and still forbid tool calls. Prompts are 45.6–54.4K tokens; each new turn adds ~66.
- **Dry run** against prod oMLX (Qwen3.8): the tool-call history is accepted, 45K of 46K tokens were cached after priming, and there were no errors.

## Plan for the Hermes serving tests

The same harness, settings and analysis as OpenClaw; only the job file changes.
1. **Screen:** `run_screen.sh hermes-screen-20261205 private/jobs-hermes.json`, 12 cells + anchors × 3 runtimes, about 3 hours. The cold cells take longer because the prompts are 50K.
2. **Repetitions:** `run_final.sh hermes-final-20261205 private/jobs-hermes.json`, about 40 minutes.
3. Compare with OpenClaw: speed, cache behavior, quality gate, MTP acceptance.
