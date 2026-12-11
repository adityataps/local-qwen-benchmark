---
created: '2026-12-04'
modified: '2026-12-10'
tags:
  - homelab
  - llm-serving
  - qwen4
  - benchmarks
status: done
type: plan
---

# Qwen4 — Experiment Plan

**Question:** which Qwen4 serving configuration is best for **OpenClaw** on the Mac Studio? The levers are the provider-side optimizations: **MTP speculative decoding** and **continuous batching**, plus the cache and memory settings that decide whether they pay off. Hermes is out of scope for now. The setup is in [[Qwen4 - Inventory (2026-12-04)]].

**How it differs from the Nov run** ([[Two Agents, One Qwen - Batching vs MTP on a Mac Studio]]): that run was automated and overnight, with a synthetic backlog. This one goes step by step, with a checkpoint at each phase where we look at the data together before moving on. The workload comes from what OpenClaw actually sends.

## Runtimes and weights

A **runtime** is the server program. The **weights** are the quantized checkpoint it loads. "oQ4e" is a weight format, not a runtime. Each runtime here loads its own build of Qwen4, which matters when comparing them.

| Runtime | Version | Qwen4 weights | Role | MTP / speculation | Batching | When |
|---|---|---|---|---|---|---|
| **Ollama** | 0.40.20 | Ollama's own Qwen4 tag: `q4_K_M` (GGUF, 37 GB) or `nvfp4` (MLX, 36 GB). Not downloaded yet | **Baseline:** Qwen4 the out-of-the-box way. Every oMLX and MTPLX result is reported against it | Ollama's built-in speculative decoder, left at its default (on by default in Nov; whether the Qwen4 tag uses it is unconfirmed) | `OLLAMA_NUM_PARALLEL` | Phase 3a |
| **oMLX** | 0.8.5 (`omlx-085/`) | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @ `1818a053e7` (33 GB) | **Main subject:** what MTP and batching add on top of the baseline | Lightning MTP, **on/off** | continuous batching, up to 4 | Phase 3b |
| **MTPLX** | installed venv (`mtplx/`) | needs an MTPLX Qwen4 pack. None published as of 2026-12-04 | Best-case single-stream MTP | MTP with tunable draft depth | none (one request at a time, per Nov) | once a pack exists |

Qwen3.8 production isn't part of the comparison (decided 2026-12-04). Everything is Qwen4.

**Caveat:** Ollama and oMLX load different 4-bit builds of Qwen4, so an oMLX-vs-Ollama gap mixes the runtime's optimizations with the weight format. The oMLX MTP-off vs MTP-on comparison has no such problem: same runtime, same weights. The quality gate matters more because of this.

## Variables

| Factor | Levels | Set where | Why it matters |
|---|---|---|---|
| MTP | off, on | model setting (server restart) | Speeds up a single stream. The benefit usually shrinks as the batch grows, because the GPU is already busy |
| Concurrent requests (batching) | 1, 2, 4 | client (server cap fixed at 4) | Lets agents and subagents decode together instead of queueing. Add 8 if Phase 1 shows more than 4 requests overlapping |
| Prefix cache | cold, warm | client (a random tag at the start of the prompt makes it cold) | Nov showed cache reuse decides the batching-vs-MTP winner |
| Thinking | off, on | client (`chat_template_kwargs.enable_thinking` per request) | OpenClaw marks the model `reasoning: true`. Reasoning makes replies much longer, which changes the MTP and batching trade-off |

**Design (decided 2026-12-04):**

| Runtime | Grid | Cells | Downtime windows (~15 min) |
|---|---|---:|---:|
| Ollama (baseline) | concurrency 3 × cache 2 × thinking 2. The MTP axis is replaced by Ollama's default speculation | 12 | 2 |
| oMLX | MTP 2 × concurrency 3 × cache 2 × thinking 2 (full factorial) | 24 | 4 |
| MTPLX | MTP on/off × cache × thinking. Concurrency is run only to show queueing. Exact grid set once a pack exists | TBD | TBD |

Every oMLX cell has a matching Ollama cell with the same concurrency, cache state, thinking setting and job list. That gives each optimization a speedup ratio against the baseline.

Held fixed everywhere: Qwen4-35B-A3B, 64K context, concurrency cap 4, the same job list, temperature 0 where the workload allows. oMLX only: n-gram table resident (40 GiB peak in screening).

**Metrics** (per request and per run): TTFT, decode tok/s and TPOT (time per output token, = 1000 ÷ decode tok/s; added 2026-12-10), end-to-end turn latency, makespan of a burst, cached tokens, MTP acceptance rate, peak wired memory, errors, and tool-call validity.

## Phases

### Phase 1: Characterize real OpenClaw traffic (no downtime)
Read prod oMLX logs and OpenClaw session data to learn: prompt sizes, output lengths, how often requests overlap (true concurrency), cache hit rate, thinking use, and tool-call frequency.
**Checkpoint:** agree on the workload shape and the decision criteria (for example, "p50 interactive turn latency first, burst makespan second").

### Phase 2: Build the harness together (no downtime)
A small client that replays OpenClaw-shaped requests (its real system prompt and tool schemas, multi-turn, with session-affinity headers) at chosen concurrency against any OpenAI-compatible endpoint, and logs the metrics above to JSONL. Read and run each piece by hand. Try it against the running prod server first, to test the harness only, not as a data point.
**Checkpoint:** the dry run gives sane numbers.

#### Phase 2 status: harness built and dry-run passed (2026-12-04)
Everything is in `~/.local/share/llm-serving-trial/qwen4-exp/`. Captured prompts and jobs are in `private/` (mode 700).

| File | What it does |
|---|---|
| `phase1_traffic.py` | Phase 1 traffic stats from OpenClaw's agent databases (`--class interactive\|cron`) |
| `capture_openclaw.py` | Records OpenClaw's exact request with a fake server and a per-run config override. No inference, no config change |
| `make_jobs.py` | 12 jobs = 4 sessions (2 at ~24.5–24.9K, 2 at ~39.7–39.9K tokens) × 3 long-answer questions. Real 21.3K envelope plus public oMLX docs as conversation history |
| `bench.py` | Runs one cell: primes sessions (warm) or adds a random tag at the start (cold), keeps C requests in flight, streams, samples memory every second, parses oMLX MTP stats from the server log. Writes `requests.jsonl` and `summary.json` |

**Dry run** against prod Qwen3.8 (harness check only; 4 jobs, C1, warm, thinking on):
- All replies hit the 512 cap (~300 reasoning tokens), with no tool calls.
- 92% of the prompt came from cache. oMLX reuses in 4,096-token pages, so up to ~3K of the tail is recomputed, which matches production.
- Time to first token 1.2–5.1 s, decode ~70 tok/s, peak 78.8 GiB locked, no swap.
- MTP accepted 74% of drafts and gave 2.0 tokens per forward pass.

### Phase 3a: Ollama baseline (two short downtime windows)
Download the Ollama Qwen4 tag (ask first). Start Ollama with the baseline settings, then run 12 cells: one window with thinking off, one with thinking on. Record whether its speculative decoder engages.

### Phase 3b: oMLX 24-cell screen (four short downtime windows)
One window for each MTP × thinking combination. Each window runs 3 concurrency levels × cold/warm = 6 cells, with the server logs open as we go. Single repetition.
**Checkpoint:** speedup over the Ollama baseline per cell, the MTP main effect and its interactions (does MTP still help at C4? with thinking on?). Pick 2–3 oMLX finalist configurations.

**Phase 3 status (2026-12-04): done.** All 36 cells ran with 0 errors. Results: [[Qwen4 - Phase 3 Screening results]]. Finalists: oMLX MTP on (best at C1) and oMLX MTP off (best at C4), plus the Ollama baseline. Ollama ran first as one window, instead of the two windows planned. oMLX ran as one window per MTP setting, with all 12 cells each.

### Phase 4: Finalists, three repetitions (one longer window)
Three repetitions of each oMLX finalist, the matching Ollama baseline cells, and the MTPLX configuration if a pack exists by then. Report ranges.

**Phase 4 run (2026-12-05, `final-20261205`):** the warm, thinking-on cells at C1, C2 and C4, × 3 runtimes × 3 repetitions (`run_final.sh`). Each repetition restarts every server and rotates the runtime order. All runtimes get byte-identical prompts within a repetition, so `quality.py` can compare MTP on and off reply by reply. MTPLX: no Qwen4-35B-A3B pack has been published yet; the only Qwen4-generation pack is for the 125B Flash Next preview.

**Phase 4 status (2026-12-05): done.** 27 cells with 0 errors; the quality gate passes. Results: [[Qwen4 - Phase 4 Repetitions]]. oMLX MTP on generates 13% faster than MTP off at C1, and is 4–6% behind it at C2 and C4. Recommendation: oMLX MTP on, pending Phase 5.

**Scope change (2026-12-05): Hermes added.** Run Phases 1–4 on Hermes-shaped traffic as well, then make Phase 5 a real-task comparison of Hermes and OpenClaw on the winning server. Hermes Phases 1–2 are done: [[Qwen4 - Hermes Phases 1-2]].

**Hermes Phases 3–4 status (2026-12-05): done.** The screen gave 42 runs and the repetitions 27 cells, all with 0 errors, and the quality gate passes. Results: [[Qwen4 - Hermes Phases 3-4]]. The ranking matches OpenClaw's. MTP on generates 15% faster than MTP off at C1 and is 5–6% behind at C2 and C4. The main difference between the agents is thinking length: Hermes hit the 512-token cap in 22–30 of 36 replies, against 2–7 for OpenClaw. Recommendation: oMLX MTP on for both agents. Next is Phase 5, real tasks through both agents. The draft is in [[Qwen4 - Phase 5 Plan]].

**Phase 5 status (2026-12-05): done.** 48 runs (8 tasks × 2 agents × 3) on the oMLX MTP-on test server, with no fallbacks, no malformed tool calls and a clean restore. Results: [[Qwen4 - Phase 5 Results]]. Accuracy: Hermes 24/24, OpenClaw 23/24. Hermes is faster: median 17 s per task against 47 s, of which about 23 s is OpenClaw's headless startup; on model time alone it's 15 s against 23 s. 

**Phase 5b and cutover (2026-12-05): done.** Through its real gateway, OpenClaw's overhead drops to about 1 s, and the gap to Hermes shrinks to 1.3× at the median (18.6 s vs 24.9 s), with both at 24/24. **Production now runs oMLX 0.8.5 + Qwen4-35B-A3B-oQ4e-mtp with MTP on** for both agents (cutover 13:07; rollback with `qwen4/cutover.sh rollback`). Details: [[Qwen4 - Phase 5 Results]].

### Phase 5: Real-agent validation
Point one OpenClaw agent (`general`, say) at a candidate server on `:8003` and run a fixed set of real tasks. Check tool-call correctness, thinking behavior, and the extra exact-answer check Qwen4 failed in the screening run.

### Phase 6: Decision and cutover
Write the recommendation. If it's a change, do the OpenClaw config edit (with a backup) and the launchd swap as a deliberate, reversible step.

## Decisions (2026-12-04)
- [x] **Runtimes:** **Ollama Qwen4 is the baseline.** The comparison is oMLX 0.8.5 with MTP on and off, plus MTPLX once a Qwen4 pack is published. Qwen3.8 production isn't a baseline.
- [x] **Downtime:** tests can run any time. Production oMLX and the OpenClaw and Hermes gateways may be stopped for the duration of a test window, then restored.
- [x] **Reply length:** capped, so every cell does the same amount of work (as in Nov). The value is set in Phase 2: 512 tokens is the proposal, above OpenClaw's p90 of 415 (see [[Qwen4 - Phase 1 OpenClaw traffic]]).
- [x] **Ollama baseline:** upgraded to 0.40.21 (needed for the Qwen4 tag), default tag `qwen4:35b-a3b`, run by hand on `127.0.0.1:11434` with the homelab settings and `NUM_PARALLEL=4`. The launchd job stays disabled.
- [x] **Thinking:** test both on and off, fully crossed with the other factors (24-cell design). Long reasoning output is where MTP and batching may behave differently.
- [x] **Success criteria:** all four count: interactive latency, concurrent throughput, memory headroom, and answer and tool quality. Quality is a **gate** (a configuration that fails it is out), memory a **constraint** (leave headroom for one other model), and latency and throughput are **scored**. The weighting is set after Phase 1, once we know how often OpenClaw actually runs requests in parallel.

## Open items
- [x] Default Ollama tag `qwen4:35b-a3b` resolved to **`nvfp4`** (MLX backend), 56.8B params. Thinking levels false/low/medium/high/xhigh/max, default `high`.
- [ ] **Cutover note (Phase 6):** OpenClaw sends `reasoning_effort: "medium"`. Qwen4's tokenizer only accepts `xhigh`, `high`, `low` and `off`, and oMLX steps up an unsupported level (`omlx/reasoning_effort.py`), so on Qwen4 **`medium` becomes `high`**. Expect more reasoning per turn than Qwen3.8 unless OpenClaw's thinking level is changed.
- [x] **Thinking levels in the harness:** "on" = `reasoning_effort: "high"` (what OpenClaw's `medium` becomes on oMLX, and Qwen4's and Ollama's default), "off" = `"off"`. Same on both runtimes, checked in the dry runs.
- [ ] **Ollama context:** start the test server with `OLLAMA_CONTEXT_LENGTH=65536`. The OpenAI-compatible endpoint can't set `num_ctx` per request, and a smaller default would silently truncate 40K prompts.
- [ ] Optional, later: a local Langfuse (self-hosted, so prompts stay on the box) for inspecting individual traces and scoring quality in Phases 4–5. Left out for now (2026-12-04). The harness's per-request JSONL keeps prompt, reply and usage, so it can be imported afterwards. Timing stays in local JSONL either way. LangSmith cloud was ruled out because the workload uses OpenClaw's real system prompt and tools.
- [x] Check for an MTPLX Qwen4 pack before Phase 4. None for Qwen4-35B-A3B (2026-12-05).
- [ ] Explain the 7/8 exact-check result from the screening run during Phase 5.
