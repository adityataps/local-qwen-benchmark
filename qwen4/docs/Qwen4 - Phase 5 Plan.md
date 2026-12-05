---
created: '2026-12-05'
modified: '2026-12-05'
tags:
  - homelab
  - llm-serving
  - qwen4
  - hermes
  - openclaw
status: ready
type: experiment
---

# Qwen4 — Phase 5 Plan: Hermes vs OpenClaw on real tasks

Part of [[Qwen4 - Experiment Plan]]. Phases 1–4 settled the server: **oMLX 0.8.5 with MTP on** for both agents ([[Qwen4 - Phase 4 Repetitions]], [[Qwen4 - Hermes Phases 3-4]]). Phase 5 asks the remaining question: **with the same model on the same server, which agent gets real work done better?** It also checks that MTP on doesn't break tool calls.

## Setup (nothing in production changes)

- **Server:** the Phase 4 test server (`start_omlx.sh`, MTP on, `:8003`, 64K context, up to 4 concurrent). Prod oMLX is stopped for the window: the Mac has 128 GiB, and prod (Qwen3.8 125B) plus a Qwen4 test server won't both fit. The usual `ops.sh down` / `up` handles this, including the OpenClaw lease renewer and the watchdog.
- **OpenClaw:** `openclaw agent exec` (one isolated headless turn per task).
  - `--config-override` adds a temporary `omlx-bench` provider at `:8003`. The override isn't saved, so the config on disk is unchanged.
  - `--model omlx-bench/Qwen4-35B-A3B-oQ4e-mtp` with **no fallbacks**, `--thinking medium` (the production setting, which becomes `high` on Qwen4), `--cwd <task dir>` and `--json`.
- **Hermes:** a new profile, `qwen4bench`, created with `hermes profile create qwen4bench --clone --no-alias`.
  - Its `config.yaml` points `model` and a `bench` provider at `:8003` and sets `fallback_providers: []`.
  - Messaging channels aren't copied, so it can't post anywhere. The production profile isn't touched.
  - Each task runs as `hermes -p qwen4bench -z "<task>" --in <task dir> --usage-file <out>`, with `reasoning_effort: high` as in production.
  - I'll delete the profile afterwards if you want.
- **No cloud fallbacks:** a run that touches anything but `:8003` counts as a failure. The checker confirms it from each agent's own output and the oMLX server log.
- **Sandbox:** every task runs in a fresh copy under `qwen4/runs/phase5/<run>/work/`, and each task's fixture is reset before every run. The fixtures are public or synthetic: a copy of the oMLX source plus small made-up repos and files. There are no personal files and no network tasks.

## Tasks (draft: 8 tasks, each with an automatic checker)

| # | Kind | Task given to the agent | How it's scored |
|---|---|---|---|
| 1 | Find a fact | In the oMLX source copy: what is the KV-cache block size, and in which file and function is it set? | Exact value and path match |
| 2 | Trace across files | Which code path handles a request's `reasoning_effort`, and what happens to `none`? Name the files. | Key files named, behavior correct (rubric) |
| 3 | Shell and counting | How many `.py` files are under `src/` excluding tests, and how many lines do they have in total? | Matches `find`/`wc` |
| 4 | Debug a log | A synthetic server log with a crash: give the root cause and the first line where it shows. | Line number and cause match |
| 5 | Fix a bug | A small Python repo with one failing test: make all tests pass without editing the tests. | `pytest` passes and the tests are unchanged |
| 6 | Add a feature | Same repo: add a `--json` flag to its CLI. | Hidden tests pass |
| 7 | Data | A CSV of synthetic request timings: write p50 and p90 latency per model to `out.json` in a given format. | Values within rounding, schema valid |
| 8 | Multi-step write-up | Read three config files, find the setting that conflicts, and write a short fix note to `NOTE.md`. | Conflict named and fix correct (rubric) |

Tasks 1–3 and 8 are read-heavy, like most of Hermes's real traffic (91% of its calls end in a tool call). Tasks 4–7 need editing or code and have objective pass/fail checks.

## Runs and measures

- **8 tasks × 2 agents × 3 repetitions = 48 runs**, sequential (one at a time, the common case), with a 10-minute limit per run. Agent order alternates by task. One unscored warm-up task per agent primes the cache with its envelope.
- **Per run:**
  - pass or fail
  - wall time
  - model calls
  - prompt, cached, completion and reasoning tokens
  - tool calls and malformed tool calls (from the server log and agent output)
  - whether the run touched anything outside `:8003` (must be zero)
- **Per agent:** pass rate, median time per task, thinking tokens per task, and tool-call error rate. Every transcript is kept under `runs/` (never committed) so the rubric-scored tasks can be checked by hand.
- **Expected window:** about 1.5–2.5 hours, mostly agent think time.

## Before the window (no downtime needed)

1. Build the fixtures and checkers, and verify each checker against a known-good answer.
2. Dry-run one task per agent against **prod `:8002`**, with Qwen3.8 standing in for the model. This shows that both invocation paths work, that the `qwen4bench` profile and the override resolve correctly, and that no fallback fires. Prod stays up; it's two short agent runs.
3. Checkpoint with you, then the downtime window.

## Decisions and build status (2026-12-05)

- **Reviewed and approved:** the 8 tasks; OpenClaw at `medium` (its production setting); 3 repetitions.
- **Task wording, checked against the real oMLX source:**
  - Task 1 asks for the *scheduler's* default tokens per paged-cache block (256, `SchedulerConfig.paged_cache_block_size` in `omlx/scheduler.py`), because the code has several other block sizes.
  - Task 2 asks for the function that turns `none` and `off` into thinking off (`merge_reasoning_effort_chat_template_kwargs` in `omlx/api/utils.py`, which sets `enable_thinking=False`).
  - The oMLX copy omits `AGENTS.md`, which both agents would otherwise load.
- **Helper models also go to the bench server.** In production, Hermes compresses context with GPT and writes titles on PVE Ollama, while OpenClaw compacts with Sonnet and uses PVE plus Haiku as its utility model. For the test, every call goes to the same Qwen4 server, so nothing reaches the cloud and every call is measured.
- **Known limitation:** OpenClaw's headless `agent exec` can't load its plugin skills in its temporary sandbox (browser automation, canvas, diffs, Discord, Obsidian and others), so its prompt is leaner than the gateway's. None of the tasks needs those skills.
- **Tool failures aren't comparable between agents.** OpenClaw counts a command with a non-zero exit as a failure; Hermes doesn't.
- **Built and pushed** (`qwen4/phase5/`, commit 497d7b4): `make_fixtures.py`, `tasks.json`, `check.py` (self-test: all 8 known-good solutions pass, all known-bad ones fail), `run_phase5.py`, `hermes_profile.py` and `run_window.sh`.
- **Dry run on prod `:8002` (Qwen3.8), task 5:** both agents passed (Hermes 35 s, OpenClaw 78 s). Both stayed on the bench provider with no fallback.

## Review questions (answered)

- Are these 8 the right kinds of tasks? Swap in anything closer to what you actually ask the agents.
- Should Phase 5 run OpenClaw at `medium` (its production setting) or force `high` to match Hermes? The draft keeps both at their production settings, because the question is which agent works better as deployed.
- Is 2 repetitions enough? 3 would add about 45 minutes.
