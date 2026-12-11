---
created: '2026-12-05'
modified: '2026-12-10'
tags:
  - homelab
  - llm-serving
  - qwen4
  - benchmarks
status: results-in
type: experiment
---

# Qwen4 — Phase 3 Screening results (2026-12-04)

Part of [[Qwen4 - Experiment Plan]]. The workload comes from [[Qwen4 - Phase 1 OpenClaw traffic]]: 12 OpenClaw-shaped jobs per cell (6 × ~25K and 6 × ~40K-token prompts, 4 sessions). Every reply was capped at 512 tokens and every reply reached the cap.

**Run:** `screen-20261204` in `local-qwen-benchmark/qwen4/runs/` on branch `feat/qwen4-serving-experiment`. 36 cells: 3 runtimes × 12 cells. 432 replies, 0 errors. One repetition per cell, so differences under ~10% may be noise.

## What was compared

| Label | Runtime | Weights | Notes |
|---|---|---|---|
| `ollama-baseline` | Ollama 0.40.21 | `qwen4:35b-a3b` | `NUM_PARALLEL=4`, 64K context, q8 KV cache |
| `omlx-mtp-off` | oMLX 0.8.5 | `Qwen4-35B-A3B-oQ4e-mtp` | Lightning MTP off, n-gram table resident |
| `omlx-mtp-on` | oMLX 0.8.5 | same | Lightning MTP on |

Both oMLX configurations run up to 4 concurrent requests. Thinking on = `reasoning_effort: high`. Thinking off = `off` on oMLX and `none` on Ollama.

## Warm cells (the shared history is cached, the new turn is not)

| Warm cell | Ollama | oMLX MTP off | oMLX MTP on |
|---|---|---|---|
| C1 generation speed, thinking on | 95 tok/s | 108 tok/s | **126 tok/s** |
| C1 generation speed, thinking off | 94 tok/s | 108 tok/s | **126 tok/s** |
| C1 TPOT, thinking on / off | 10.6 / 10.8 ms | 9.5 / 9.4 ms | **8.1 / 8.0 ms** |
| C2 total throughput, thinking on / off | 81 / 114 tok/s | **133** / 113 tok/s | 126 / **126** tok/s |
| C4 total throughput, thinking on / off | 119 / 141 tok/s | **168 / 168** tok/s | 157 / 134 tok/s |
| Time to first token, median | 0.3–0.6 s | 0.5–1.1 s | 0.5–1.1 s |
| MTP draft acceptance | — | — | 55–71% |

TPOT (time per output token) is the average gap between streamed tokens after the first, so lower is better; it is 1000 ÷ the per-request generation speed. Added 2026-12-10 from the stored measurements (`add_tpot.py`); nothing was re-run.

- **One request at a time:** MTP on is fastest. It generates 17% faster than MTP off and about 34% faster than Ollama.
- **Four requests at once:** MTP off has the highest total throughput. When requests are batched, MTP's extra work costs more than it saves, especially with thinking off.
- **Two requests at once:** about a tie between MTP on and off.
- **Ollama:** starts answering slightly sooner (0.3 s versus 0.5 s) but is slower everywhere else. At C2 with thinking on it kept only 92% of the prompt cached. It seems to keep one cache per request slot, so concurrent sessions can push each other out.

## Cold cells (nothing cached)

About **20 tok/s total for every runtime and concurrency level**. A 25–40K-token prompt is read at about 1.2K tok/s on Ollama and 1.4K tok/s on oMLX. That gives 24–30 s to the first token at C1 and C2, and 50–66 s at C4. MTP still speeds up generation after the prompt is read: 128 tok/s with MTP on, 108 with MTP off, at 75–79% acceptance. But prompt reading dominates, so total throughput doesn't change. It shows in TPOT too: about 8–11 ms at C1, but 45–50 ms at C2 and 86–102 ms at C4, because a stream stalls whenever the server reads another request's prompt. **For OpenClaw, keeping the cache warm matters more than any engine setting.**

## Memory and quality

- **Peak wired memory:** Ollama 38 GiB, oMLX MTP off 45 GiB, oMLX MTP on 46 GiB. That leaves plenty of headroom on 128 GiB.
- **Quality gate:** all three pass (`quality.py`). There were no errors, no tool calls (the jobs forbid them) and no repetition loops. In thinking-on cells, 1–3 of each 12 replies spent the whole 512-token budget thinking and showed no answer. That's a limit of the test cap, not a fault. Thinking took a median of 11–22% of the budget.
- **MTP and identical text:** the screening prompts carried random tags, so MTP on and off couldn't be compared reply by reply. Phase 4 sends identical prompts to every runtime so they can be.

## Problems found and fixed during the run

1. **Cold cells weren't fully cold.** Qwen4's template renders the tool block (3.4K tokens) before the system prompt, so tagging only the system prompt left 11% cached. The fix tags the first tool's description too. Ollama's six cold cells were rerun.
2. **"Warm" meant two different things.** Depending on run order, a warm cell could reuse an earlier cell's identical full prompt (100% cached, almost nothing to read) or just the shared history. The fix puts a unique tag at the start of each request's new turn (commit `00bf672`). The warm cells for Ollama and MTP off were rerun; MTP on ran with the fix from the start. Superseded results are in `runs/screen-20261204/_superseded/`.
3. **The OpenClaw suspension lapsed after 2 minutes** (16:11). Three `main` agent turns hit prod oMLX while it was down and fell back to `gpt-6.1-sol`. None of that traffic reached the test servers. `ops.sh` now renews the lease every 45 s.

## Takeaway for OpenClaw

OpenClaw mostly sends one request at a time (see [[Qwen4 - Phase 1 OpenClaw traffic]]), so **oMLX with MTP on** leads. **MTP off** is the alternative if parallel traffic becomes common. Ollama is behind in both cases. Phase 4 repeats the warm, thinking-on cells three times on all three runtimes to check these gaps.
