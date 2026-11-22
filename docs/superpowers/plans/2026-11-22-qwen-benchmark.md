# Qwen Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproduce the approved serial versus batched Qwen performance and quality experiment.

**Architecture:** A notebook calls a small Python package. The streaming client writes raw events and derives honest content/closure metrics; a Mac-only coordinator snapshots and restores services, isolates server state, and runs counterbalanced conditions. Private prompt captures stay outside git and outside grading payloads.

**Tech Stack:** Python 3, httpx, Jupyter/nbclient, pandas/matplotlib, Anthropic REST API, launchctl.

**Spec:** docs/spec.md

## Global Constraints

- Mac Studio loopback client; exactly one loaded engine.
- No private system/tool context sent to Claude.
- Same fixed 16 jobs at concurrency 1/2/4; three repetitions after pilot.
- Preserve current service state, checkpoint each trial and restore on failure.
- Cold-prefix primary; explicitly labelled warm-prefix secondary.
- Initial Claude budget $4, no automatic account funding.

## Review Focus

- Missing usage, failed/truncated streams and delayed terminal events cannot inflate throughput.
- Semaphore waiting must count toward user-visible latency.
- Interrupted service transitions must retain a usable recovery receipt.
- Cache reuse and different weights must be visible in the result labels.
- Judge payloads must exclude the private replay prefix and enforce the cost bound.

### Task 1: Streaming metrics and workload admission

**Files:** qwen_bench/metrics.py, qwen_bench/client.py, tests/test_metrics.py, tests/test_client.py

**Interfaces:** `measure(events, ready_s, dispatch_s, terminal_s, usage, success) -> dict`; `run_trial(endpoint, jobs, concurrency, output_dir) -> dict`. Events contain monotonic timestamps and raw parsed packets.

- [ ] Write failing tests: 8 tokens from first=1,last=3 means 3.5 tok/s; terminal=8 does not change decode; ready=0,dispatch=2,first=3 means queue-inclusive TTFT=3 and service TTFT=1; missing tokens yields no invented rate; failed request excluded from success numerator. HTTP fixture verifies streamed timing before closure and bounded concurrency.
- [ ] Run `python3 -m unittest discover -s tests -v`; expected missing implementation failure.
- [ ] Implement raw SSE/NDJSON parsing, content/reasoning/tool event extraction, success/error handling, bounded client admission and summaries.
- [ ] Run suite; expected all tests pass. Commit.

### Task 2: Frozen prompts and synthetic tasks

**Files:** qwen_bench/workloads.py, scripts/capture_prompts.py, tests/test_workloads.py

**Interfaces:** `build_jobs(envelopes, tasks, limit=16) -> list`; private envelopes are messages+tools; judge items include only task/reference/output.

- [ ] Write failing tests for balanced mixed jobs, distinct task IDs, unchanged envelopes, deterministic hashes, objective answers and privacy of grading payloads.
- [ ] Run suite; expected new tests fail.
- [ ] Export Hermes using its offline inspection builder; export OpenClaw via installed builder or isolated request capture. Freeze timestamps and hash all inputs. Build 24 reference-backed tasks, including code/JSON and grounded answers.
- [ ] Run suite; expected pass. Commit.

### Task 3: Mac service isolation and engine lifecycle

**Files:** qwen_bench/host.py, qwen_bench/experiment.py, tests/test_host.py

**Interfaces:** saved receipt lists managed loaded services, app paths and config hashes; `restore(receipt)` is idempotent. Engine context managers yield `endpoint` settings to Task 1.

- [ ] Write failing tests for state-specific restore selection and non-overwriting receipts/results.
- [ ] Run suite; expected new tests fail.
- [ ] Implement snapshot, quit agents/stop loaded supervisors, exclusive engine startup/stop, cache controls, memory sampling, trial resumption and recovery command. Inspect model compatibility before any Ollama import; do not convert weights mid-test.
- [ ] Run suite and pilot on Mac Studio. Expected valid raw metrics, no concurrent background inference, restoration receipt verified. Commit.

### Task 4: Notebook, Claude grading and report

**Files:** Benchmark.ipynb, qwen_bench/judge.py, qwen_bench/report.py, tests/test_judge.py, README.md

**Interfaces:** notebook imports Tasks 1–3; Claude payload consumes synthetic task/reference/response only; reports consume raw trial JSON.

- [ ] Write failing tests for cost reservation, secret-prefix exclusion and malformed/partial judge results.
- [ ] Run suite; expected new tests fail.
- [ ] Implement notebook sections, cost preflight and capped judging, plots, manifests and provenance. Execute pilot, then agreed matrix unless pilot reveals invalid comparisons; label exclusions and preserve failures.
- [ ] Run whole suite and notebook analysis execution, inspect outputs, restore/verify services. Commit and request a fresh whole-project review; fix significant findings with regression tests.
