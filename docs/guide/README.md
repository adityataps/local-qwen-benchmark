# Results guide: two agents, one Qwen

This guide is the plain-language way into the benchmark. The result READMEs under [`results/`](../../results/README.md) remain the evidence trail. This guide explains them and does not add new measurements.

## The story in one paragraph

Hermes Agent and OpenClaw shared one Qwen model through Ollama on a 128 GB M4 Max Mac Studio, and they took turns generating. Would a different server let them run at the same time and finish sooner? Two speedups compete. **Continuous batching** (oMLX) pushes several conversations through the model together. **MTP speculative decoding** (MTPLX) makes one conversation decode faster: it drafts a few tokens ahead and checks them in one pass. The answer turned on whether the server could reuse its cache of each agent's long system prompt (about 17–20K tokens). With no reuse (**cold**), serial MTPLX MTP narrowly beat four-client oMLX, though single-client oMLX MTP was a little faster than both. With reuse (**warm**), four-client oMLX finished the same backlog about **1.74× faster** than serial MTPLX MTP.

## Trial timeline

The trials ran over five days. Only #4 and #5 back the headline findings. The others are side quests that fixed problems along the way, but each one explains something in the final setup.

| # | Date | What it was | Where | Status |
|---|---|---|---|---|
| 0 | Nov 20–21 | Short-prompt probe. Ollama 0.40.16 accepted two simultaneous requests but generated them one after the other, with zero overlap. A quick 256-token pair test followed: oMLX (MTP off, no native kernels) decoded at 49.59 tok/s and finished the pair in 7.515 s, with 6.721 s of overlap. MTPLX MTP decoded at 79.13 tok/s and finished in 6.463 s, with no overlap. | [Background](background.md#why-ollama-took-turns) (from the author's private research notes) | Historical hook. Small, not robust |
| 1 | Nov 22–23 | Corrected four-engine run. Before it, a first diagnostic chat pass found two confounds: oMLX silently dropped the tool schemas, and Ollama reused cached prompt tokens. #1 fixed the prompts by rendering them with a shared template and sending them raw, then calibrated them at 16,692 Hermes and 20,018 OpenClaw tokens on all four configurations. Ollama still reused thousands of prefix tokens in its first full throughput condition, so the cache guard stopped the run. | [incomplete-four-engine](../../results/2026-11-22-incomplete-four-engine/README.md) | **Invalid.** Don't use for findings |
| 2 | Nov 23 | oMLX native-kernel A/B: optional compiled Metal kernels absent vs built. | [omlx-native-kernels](../../results/2026-11-23-omlx-native-kernels/README.md) | Complete, standalone |
| 3 | Nov 23 | MTP metadata repair. oMLX couldn't load the MTP head because of a shape mismatch. Six quantization overrides fixed loading, but the head accepted zero drafts. | [omlx-mtp-repair](../../results/2026-11-23-omlx-mtp-repair/README.md) | Complete. Superseded by #3b |
| 3b | Nov 23–24 | MTP norm fix. Two MTP input norms use a different convention. With them corrected, oMLX accepted drafts (319 at C1). | [Final comparison, norm diagnostic](../../results/2026-11-24-final-comparison/README.md#mtp-norm-convention-diagnostic) | Short diagnostic |
| 4 | Nov 24 | **Final five-configuration comparison**: cold backlog ×3, single requests, pairs, one warm run, answer quality with Claude grading. The first real-agent check failed. | [final-comparison](../../results/2026-11-24-final-comparison/README.md) | **Primary** |
| 5 | Nov 24 | **Warm replication** (three warm runs in total) plus a rerun of the real Hermes/OpenClaw tool check, which passed. | [warm-replication](../../results/2026-11-24-warm-replication/README.md) | **Primary for warm** |

## Glossary

### The five configurations

The result files use internal IDs. This guide uses the readable names.

| Readable name | Internal ID | What it is |
|---|---|---|
| MTPLX AR (serial) | `mtplx-ar` | MTPLX server, speculation off, serial scheduler (one request at a time). |
| MTPLX MTP (serial) | `mtplx-mtp` | MTPLX server, MTP speculation at depth 3 (drafts up to three tokens ahead), serial scheduler. |
| oMLX AR (batched) | `omlx-ar-native` | oMLX server with continuous batching, native kernels and the norm overlay. MTP off. |
| oMLX MTP (batched) | `omlx-mtp-native` | Same as above with MTP on. |
| Ollama (as installed) | `ollama-ar` | The Ollama install the agents used before. **The ID is misleading:** Ollama's default speculative decoder is *on*, and it uses different weights (an NVFP4/MXFP8 package). |

oMLX and MTPLX load the same checkpoint tensors. Ollama does not, so its rows show "what you had before" rather than a fair engine ranking.

### Terms

- **AR (autoregressive):** normal decoding, one token per model step.
- **MTP (multi-token prediction):** an extra head built into the model that guesses several next tokens. The main model then verifies them in one pass. Accepted guesses are free speed. Rejected ones cost a little.
- **C1 / C2 / C4:** the number of concurrent clients draining the backlog: one, two or four.
- **Backlog:** 16 fixed synthetic jobs, 8 under the Hermes envelope and 8 under OpenClaw's. Each reply is capped at 512 output tokens.
- **Envelope:** an agent's full system prompt plus tool schemas. In the final study this is 16,710 tokens for Hermes and 20,037 for OpenClaw.
- **Cold:** the full prompt is reprocessed on every request. Every engine gets identical rendered bytes through a raw completions endpoint, and prefix reuse is blocked and verified.
- **Warm (cache-enabled):** the server may reuse its prefix cache, and each engine renders the chat in its own native way. That makes warm a practical deployment comparison rather than a byte-identical one.
- **Makespan:** wall-clock time to finish all 16 jobs, including time spent queued.
- **TTFT (time to first token):** in the backlog tables this includes queueing, so a job at the back of the queue has a large TTFT.
- **Prefill / decode:** prefill reads the prompt and builds the cache. Decode generates the reply token by token. See [Background](background.md#prefill-vs-decode).

## How to read the numbers

**Throughput and time-to-finish are the same measurement.** Nearly every backlog reply ran to the 512-token cap. In 57 of 60 backlog trials in the final comparison, and in all 45 of 45 in the warm replication, the backlog produced exactly 8192 = 16 × 512 tokens. So output tok/s ≈ 8192 ÷ makespan. A higher tok/s is just a shorter makespan.

**Cold runs are mostly prefill, roughly 69–76% of the time.** For each job, the single-request TTFT is about how long prefill takes:

- MTPLX MTP: (24.75 + 30.36) / 2 ≈ 27.6 s per job, × 16 ≈ 441 s of the 580.64 s makespan (about 76%).
- oMLX AR: (21.12 + 25.67) / 2 ≈ 23.4 s per job, × 16 ≈ 374 s of 545.50 s (about 69%).

That's why cold backlogs show only about 12–16 tok/s even though single-stream decode runs at roughly 39–73 tok/s. Most of the clock goes to reading prompts.

**Prefill and decode likely respond differently to batching.** The standard explanation is that prefill is compute-bound, so batching adds no throughput there, and interleaving several long prefills adds overhead. Decode is memory-bandwidth-bound, so batching lets several conversations share each read of the weights. These runs didn't profile the GPU. What they show (cold oMLX about 16–19% slower at C2/C4 than at C1, and warm oMLX scaling with clients) is consistent with that explanation, which is the likely reason the cold and warm answers flip. [Findings](findings.md) walks through it.

**Ranges are observed minimum–maximum over three trials or runs.** They are not confidence intervals.

## Page map

- [Findings](findings.md): the six findings and the likely reason for each, rows that look odd, caveats, and a suggested blog outline.
- [Results tables](results.md): the final numbers, deduplicated across the result READMEs, each with a "How to read" line.
- [Background](background.md): batching vs MTP, prefill vs decode, why Ollama took turns, and the repairs that made the comparison fair.
- Raw evidence: [`results/`](../../results/README.md), and method details in [methodology](../methodology.md).

## Keeping the vault copy in sync

These pages are canonical. The Obsidian post folder holds generated copies with wikilinks and attachment embeds. After editing a page here, run from the repo root:

```sh
python3 -I scripts/check_guide.py docs/guide/*.md README.md results/README.md   # links and numbers
python3 -I scripts/build_vault_pages.py --write                                 # regenerate vault pages
python3 -I scripts/check_vault.py                                               # vault links and archive layout
```
