---
created: '2026-12-05'
modified: '2026-12-10'
tags:
  - homelab
  - llm-serving
  - qwen4
  - hermes
  - benchmarks
status: results-in
type: experiment
---

# Qwen4 — Hermes Phases 3–4 (2026-12-05)

Part of [[Qwen4 - Experiment Plan]]. This follows [[Qwen4 - Hermes Phases 1-2]]. The harness, settings and analysis match OpenClaw's ([[Qwen4 - Phase 3 Screening results]], [[Qwen4 - Phase 4 Repetitions]]); only the job file changed, to `private/jobs-hermes.json` (Hermes's 13K-token envelope, 46–54K-token prompts, `read_file` tool-call history).

**Window:** 02:40–06:25, a single downtime window for both phases. Hermes's gateway was stopped and OpenClaw was suspended, with the lease renewed by the renewer throughout. No OpenClaw session was written during the window, and the restore was clean: prod oMLX was healthy on `:8002` and both gateways were back by 06:25:38.

## Phase 3: screen (`runs/hermes-screen-20261205`)

There were 42 runs (12 cells plus anchors for each of 3 runtimes) with 0 errors, and the quality gate passed. Peak wired memory was 48 GiB.

| | Ollama | oMLX MTP off | oMLX MTP on |
|---|---|---|---|
| C1 warm, generation speed | 99 tok/s | 104 tok/s | **118 tok/s** |
| C1 warm, TPOT | 10.2 ms | 9.6 ms | **8.6 ms** |
| C4 warm thinking-on, total throughput | 84 tok/s (10 s to first token, 93% cached) | 147 tok/s | **152 tok/s** |
| C1 cold, total throughput | 13 tok/s | **15 tok/s** | 14 tok/s |
| C1 cold, time to first token | 37 s | **32.5 s** | 34 s |
| C4 cold, time to first token | 93–118 s | **73.5 s** | 85–86 s |

Cold prompts are about 50K tokens, so reading the prompt takes 30–40 s before the first token at C1 and more than a minute at C4. Warm is the case that matters, because Hermes sessions are long tool loops with 78–88% of each prompt already cached (Phase 1).

## Phase 4: repetitions (`runs/hermes-final-20261205`)

The design is the same as OpenClaw's: warm, thinking on, C1/C2/C4 × 3 runtimes × 3 repetitions, rotating order. That's 27 cells and 324 replies, with 0 errors. As before, **first-cell runs are left out** of the means. The first cell after a start was slow again on every runtime; for example, Ollama C2 ran at 85 tok/s when first and 117 tok/s otherwise.

| Warm, thinking on | Ollama | oMLX MTP off | oMLX MTP on |
|---|---|---|---|
| **C1 generation speed** | 96 tok/s | 104 tok/s | **120 tok/s** |
| **TPOT, C1 / C2 / C4** | 10.5 / 16.6 / 27.5 ms | 9.7 / **13.7** / **21.7** ms | **8.4** / 14.7 / 23.0 ms |
| C1 total throughput | 92 tok/s | 96 tok/s | **109 tok/s** |
| C2 total throughput | 117 tok/s | **131 tok/s** | 123 tok/s |
| C4 total throughput | 132 tok/s (range 96–147) | **164 tok/s** | 156 tok/s |
| Time to first token, C1 / C2 / C4 | **0.21 / 0.25 / 1.10 s** | 0.35 / 0.99 / 1.53 s | 0.35 / 0.82 / 1.64 s |
| MTP acceptance, C1 / C2 / C4 | — | — | 71–74% / 64–68% / 59–73% |
| Peak wired memory | 44 GiB | 47 GiB | 47 GiB |

- **One request at a time:** MTP on generates **15% faster than MTP off** and **25% faster than Ollama**. The repetitions agree to within 2%.
- **Under concurrency:** MTP on is 6% behind MTP off at C2 and 5% behind at C4, the same small cost seen with OpenClaw.
- **Ollama is noisy at C4** again (96–147 tok/s) and is quickest to the first token at C1 and C2.

## Quality gate: pass, but with a caveat

- No errors, no tool calls, no empty answers and no repetition loops on any runtime.
- **Hermes's prompt makes Qwen4 think much longer.** In 22–30 of each 36 replies, thinking used the whole 512-token cap before any visible answer. With OpenClaw this happened in only 2–7, with a median of 12% of the budget spent on thinking. This matches Phase 1, where real Hermes desktop replies averaged 978 thinking tokens. The cap is a limit of the test, not a fault; Hermes's real traffic has no such cap.
- So the MTP on vs off answer comparison has few pairs. At C1, the visible answers were identical in 6 of 12 pairs, and the reasoning in 27 of 36 (median 100% of words agreed before the first difference). At C2 and C4 the replies diverge early with MTP on or off alike, because of batching, the same as with OpenClaw.

## Hermes vs OpenClaw: serving

Means of the runs that weren't first, warm, thinking on.

| | OpenClaw | Hermes |
|---|---|---|
| Envelope (system prompt + tools) | ~21.3K tokens | ~13.0K tokens |
| Test prompts | ~21–40K | 46–54K |
| C1 generation, Ollama / MTP off / MTP on | 94 / 108 / **123** | 96 / 104 / **120** |
| C2 total, Ollama / MTP off / MTP on | 106 / **133** / 125 | 117 / **131** / 123 |
| C4 total, Ollama / MTP off / MTP on | 127 / **168** / 161 | 132 / **164** / 156 |
| C1 time to first token, oMLX | 0.45 s | 0.35 s |
| MTP gain at C1 vs MTP off | +13% | +15% |
| Thinking hit the 512 cap | 2–7 of 36 | 22–30 of 36 |

- **On the serving side the two agents behave almost the same.** The ranking is identical, and speeds are within about 5%. The longer Hermes prompts cost little once they're cached.
- **The real difference is how much the model thinks.** Hermes's prompt plus `reasoning_effort: high` leads to long reasoning, so a Hermes turn spends far more of its time generating thinking tokens. MTP speeds up exactly that, which makes it worth slightly more for Hermes.
- Which agent does the better job is a question about task results, not serving speed. That's Phase 5.

## Recommendation

**oMLX 0.8.5 with MTP on for both agents**, on one shared server. Phase 1 showed that one request at a time covers about 90% of busy time even with both agents on prod, and that's where MTP on wins by 13–15%. When 2–4 requests overlap, it costs 4–6%.

**Next (Phase 5):** run the same real tasks through Hermes and OpenClaw against an MTP-on test server on `:8003`. Compare task success, tool-call correctness, thinking tokens and wall time per task.
