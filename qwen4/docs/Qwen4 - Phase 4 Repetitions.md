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

# Qwen4 — Phase 4 Repetitions (2026-12-05)

Part of [[Qwen4 - Experiment Plan]]. This follows the [[Qwen4 - Phase 3 Screening results]].

**Design:** the warm, thinking-on cells (C1, C2, C4) × 3 runtimes × 3 repetitions, for 27 cells and 324 replies with 0 errors. Each repetition restarts every server and rotates the runtime order. Within a repetition, every runtime gets byte-identical prompts. The window ran 01:22–01:58. OpenClaw stayed suspended throughout, with the lease renewed 47 times, and no agent turns failed.

**Run:** `runs/final-20261205/` with `run_final.sh`. Tables come from `final_summary.py`; the quality gate from `quality.py`.

## First cell after a restart runs slow

The first cell after a server start ran about **13% slow on every runtime**. For example, MTP off at C2 gave 116 tok/s when it ran first and 133 when it ran later. In repetitions 1 and 2, MTP on's C2 cell happened to run first, and that made MTP look much worse at C2 than it is. On Ollama the first cell also lost cache: 91–93% cached, and up to 5.6 s to the first token at C4. Production servers stay up for days, so the like-for-like numbers below **leave out first-cell runs**.

## Results (mean of the runs that weren't first)

| Warm, thinking on | Ollama | oMLX MTP off | oMLX MTP on |
|---|---|---|---|
| **C1 generation speed** | 94 tok/s | 108 tok/s | **123 tok/s** |
| **TPOT, C1 / C2 / C4** | 10.7 / 17.1 / 29.7 ms | 9.4 / **13.3** / **21.4** ms | **8.1** / 14.1 / 22.6 ms |
| C1 total throughput | 83 tok/s | 98 tok/s | **111 tok/s** |
| C2 total throughput | 106 tok/s | **133 tok/s** | 125 tok/s |
| C4 total throughput | 127 tok/s (range 90–140) | **168 tok/s** | 161 tok/s |
| Time to first token, C1 / C2 / C4 | **0.29 / 0.34 / 0.41 s** | 0.45 / 0.91 / 1.25 s | 0.46 / 0.95 / 1.01 s |
| MTP acceptance, C1 / C2 / C4 | — | — | 70% / 65–71% / 50–64% |
| Peak wired memory | 38 GiB | 44 GiB | 46 GiB |

TPOT (time per output token) is the average gap between streamed tokens after the first, so lower is better; it is 1000 ÷ the per-request generation speed. Added 2026-12-10 from the stored measurements (`add_tpot.py`); nothing was re-run. Under concurrency, TPOT is per request: each stream slows down while total throughput rises.

- **One request at a time:** MTP on generates **13% faster than MTP off** and **31% faster than Ollama**. The three repetitions agree to within 2%.
- **Under concurrency:** MTP costs a little. It's 6% behind MTP off at C2 and 4% behind at C4. Screening suggested 18% at C4; most of that gap came from the first-cell effect.
- **oMLX repeats almost exactly** (±2%). **Ollama is noisy when several requests run at once** (C4: 90–140 tok/s), mainly because of cache misses across its request slots.
- **Ollama is quickest to start answering** at every concurrency level. oMLX reuses its cache in ~4K-token pages, so it re-reads up to one page each time; at C4 that's about 1 s.

## Quality gate: pass

- All three runtimes had no errors, no tool calls, no empty answers and no repetition loops. Thinking took a median of 12% of the 512-token budget on oMLX and 15–18% on Ollama, which uses different weights. In 2–7 of each 36 replies, thinking used the whole budget; that's a limit of the test cap.
- **MTP is close to lossless but not bit-exact.** At C1, MTP on gave the same visible answer as MTP off in **27 of 33** replies, and the same reasoning in 32 of 36. The rest agreed up to a late point, then diverged. oMLX's log says it "skipped exact hybrid projections while Lightning MTP target verification is enabled", which is a likely source of the small numeric differences. At C2 and C4 the replies diverge early with MTP on or off, because batching changes the low-order arithmetic. This shows up as different wording, not worse answers. Phase 5 should still check real tool calls with MTP on.

## Recommendation

**oMLX 0.8.5 with MTP on** for OpenClaw. It's 13% faster for the single-request case that dominates OpenClaw traffic. It costs only 4–6% of throughput when 2–4 requests overlap, and memory is a non-issue. MTP off would only make sense if OpenClaw regularly ran several requests at once. Ollama isn't competitive on throughput, though it does start answering slightly sooner.

**Next (Phase 5):** point one OpenClaw agent at oMLX with MTP on on `:8003` and run real tasks to check tool-call correctness and thinking behavior, including the 7/8 exact-answer check. Also remember the cutover note: OpenClaw's `medium` thinking becomes `high` on Qwen4.
