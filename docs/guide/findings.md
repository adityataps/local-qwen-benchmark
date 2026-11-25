# Findings

Six findings, each with its likely reason. All numbers come from the [final comparison](../../results/2026-11-24-final-comparison/README.md) (#4) and the [warm replication](../../results/2026-11-24-warm-replication/README.md) (#5). Full tables are in [Results tables](results.md). Configuration names are explained in the [glossary](README.md#glossary).

The likely idea behind most of these is the standard one: **prefill is compute-bound and decode is memory-bandwidth-bound**, so batching mainly helps decode ([Background](background.md#prefill-vs-decode)). These runs didn't profile the GPU. The results are consistent with that explanation, but they don't prove it.

## 1. Cold: batching hurts, and serial MTPLX MTP narrowly wins the requested comparison

How to read: output tok/s on the cold 16-job backlog, median of three trials. Higher is faster.

| Configuration | C1 | C2 | C4 |
|---|---:|---:|---:|
| MTPLX MTP (serial) | 14.11 | 14.12 | 14.06 |
| oMLX AR (batched) | 15.01 | 12.61 | 12.60 |
| oMLX MTP (batched) | 15.71 | 12.82 | 12.74 |
| MTPLX AR (serial) | 12.83 | 12.83 | 12.83 |
| Ollama (as installed) | 12.21 | 12.20 | 12.21 |

- **Serial engines are flat.** MTPLX and Ollama run one request at a time, so extra clients just wait in a longer queue. The total time doesn't change.
- **Batching makes oMLX slower.** Going from one client to two or four drops oMLX by about 16% (AR) and 19% (MTP). Cold jobs are mostly prefill (see [How to read the numbers](README.md#how-to-read-the-numbers)). The likely reason is the standard one: prefill already keeps the GPU's arithmetic busy, so interleaving several 17–20K-token prefills adds overhead without adding throughput. The runs show the slowdown, not its cause.
- **The requested comparison** was serial MTPLX MTP against oMLX batching four clients. MTPLX MTP wins narrowly: 14.11 vs 12.60 (AR) and 12.74 (MTP) tok/s, or 580.64 s vs 649.93 s and 642.85 s makespan.
- **But the fastest cold setup is single-client oMLX MTP:** 15.71 tok/s, 518.72 s. oMLX prefills faster (single-request TTFT 21.77 s vs 24.75 s for Hermes). The headline pits MTPLX at its normal operating point against oMLX at its worst one.

## 2. Warm: batched oMLX finishes about 1.74× faster

How to read: output tok/s on the cache-enabled backlog, median of three runs. Higher is faster.

| Configuration | C1 | C2 | C4 |
|---|---:|---:|---:|
| oMLX AR (batched) | 44.64 | 64.06 | 93.43 |
| oMLX MTP (batched) | 55.49 | 62.06 | 90.84 |
| MTPLX MTP (serial) | 53.56 | 54.34 | 54.17 |
| Ollama (as installed) | 37.90 | 41.76 | 42.13 |
| MTPLX AR (serial) | 12.53 | 13.12 | 19.85 |

- **Batched oMLX AR at C4 finished the backlog in 87.68 s.** Serial MTPLX MTP took 152.95 s. That's 93.43 vs 53.56 tok/s, a ratio of 1.74.
- **The spread is tight.** Across the three runs oMLX AR C4 ranged 93.19–93.61 tok/s and MTPLX MTP C1 ranged 53.50–54.15.
- **Why the result likely flips:** once the long shared prefix comes from cache, prefill nearly disappears and decode is most of the work. The standard explanation is that decode is limited by how fast the weights stream from memory, and batching four conversations shares each weight read across four rows. That fits oMLX scaling from C1 to C4 while serial MTPLX stays flat, though these runs didn't measure memory bandwidth directly.
- Ignore the MTPLX AR row. Its cache often didn't engage (see [Rows that look odd](#rows-that-look-odd)).

## 3. MTP helps one conversation, but doesn't stack on batching

- **At one client, MTP helps.** oMLX warm C1 rises from 44.64 (AR) to 55.49 tok/s (MTP), about 24%. Cold C1 rises from 15.01 to 15.71. Single-request decode rises from about 47–51 to about 60–73 tok/s.
- **At four clients, it doesn't.** Warm C4 oMLX AR is 93.43 tok/s and oMLX MTP is 90.84. Cold C4 is 12.60 vs 12.74.
- **Under batching, far fewer drafts were attempted. The drafts that were attempted were accepted at about the same rate.** In the single warm run of #4, oMLX's MTP head examined 5618 draft positions at C1, 508 at C2 and 141 at C4, and accepted 3630, 317 and 97. That is about 65%, 62% and 69%. Cold, across three trials, the rate was also about 65% at both C1 (10656/16308) and C4 (7474/11567). So the drop in accepted tokens (3630 → 97 warm) comes from far fewer drafts, not worse drafts. Lost log lines don't explain it: warm C2 logged all 16 of 16 server request IDs and still examined only 508 positions. (Warm C4 logged 9 of 16.)
- **Why fewer drafts were attempted is unmeasured.** oMLX's logs record batch activation and parking messages at C2 and C4 (for example 5/5 warm C2, 15/9 cold C4) and none at C1. That is consistent with the scheduler running speculation for fewer requests while batching, but the logs don't show the decision itself. The diagnostic in #3b did show that MTP and batching *can* run together. Here they just didn't add up.

## 4. Pairs: long prompts erase the overlap

How to read: one Hermes and one OpenClaw request started together (cold), median of five pairs. Overlap is how long both replies were streaming at once.

| Configuration | Pair makespan (s) | Overlap (s) |
|---|---:|---:|
| MTPLX MTP (serial) | 71.71 | 0.00 |
| oMLX MTP (batched) | 73.04 | 1.25 |
| oMLX AR (batched) | 73.47 | 3.75 |
| MTPLX AR (serial) | 79.68 | 0.00 |
| Ollama (as installed) | 82.88 | 0.00 |

- Each request spends about 21–32 s in prefill and only about 8–13 s decoding its 512 tokens. Even on oMLX, the two replies stream together for just a few seconds, so batching has little to work with.
- **Contrast with trial #0.** With short prompts, oMLX overlapped the two replies for 6.721 s of a 7.515 s pair. The overlap that looked so promising disappears once each agent sends a 17–20K-token envelope.
- MTPLX MTP still finishes a pair slightly sooner, as it did in #0, because faster serial decoding beats a small overlap.

## 5. Answer quality: no detectable difference

- **Objective checks:** every configuration passed 14–16 of 16 at C1.
- **Blinded Claude grading:** mean correctness at C1 ranges 3.12–3.75 out of 4 across all configurations and both agents. The judge completed 71 unique judgments for $0.2433. Two candidate answers were withheld by the local privacy screen.
- **C4 cells hold only one or two graded answers each,** so a value like oMLX MTP C4 OpenClaw 1.00/4 is a single answer. It is not a trend.
- **This suite can't rank accuracy.** That fits expectations: batching and exact speculative decoding change how the model is run and are designed not to change what it answers. The ranking is about speed.

## 6. The real agents work against MTPLX

- In #5, the real Hermes and OpenClaw CLIs each used their only tool (file read) against the production MTPLX service, and each returned its exact synthetic fixture. Each made 2 model requests, 1 of them carrying a tool result. The first dispatches were 0.096 ms apart.
- The first attempt in #4 failed. OpenClaw automatically turned on Tool Search and implicitly granted `skills_read` alongside `read`. Run-only overrides fixed that without editing production configs.
- This is an integration check, not a speed result. MTPLX still generates the two replies one after the other.

## Rows that look odd

- **MTPLX AR warm C1 stayed cold in all three runs.** 12.53 tok/s matches its cold speed. Its C2 was cold in one of three runs. Reuse was observed in 41 of 45 warm conditions, and all four misses are MTPLX AR. Leave MTPLX AR out of warm comparisons.
- **Warm C1/C2/C4 aren't independent.** Within each engine block they run back to back, and the cache carries over from one level to the next. Only the engine order rotated between runs.
- **The Nov 23 kernel study and the Nov 24 final study used different prompt bytes.** oMLX AR C1 measured 15.09 tok/s in one and 15.01 in the other, but don't pool them. The final study moved the cache-busting identifier ahead of the tool schemas, which changed the prompts (Hermes measured 16,692 tokens in the kernel study and 16,710 in the final one). The kernel study's own takeaway still holds: native kernels cut Hermes TTFT from 31.06 to 21.07 s and OpenClaw from 37.72 to 25.70 s, and decode stayed about 48 tok/s.
- **Three cold backlog trials didn't hit 8192 tokens.** In the third repetition, oMLX AR C1, oMLX AR C2 and oMLX MTP C1 each had one reply end before the cap. The trials produced 7,684 or 7,924 tokens.
- **Ollama isn't an engine ranking.** It runs different weights with speculation on. Read it as "what the agents had before".
- **The serial-vs-batched table compares different client counts** (MTPLX at C1, oMLX at C4). Each engine is shown at the setting you'd actually deploy it with. It is not a like-for-like row.

## Caveats

- **Every reply is capped at 512 tokens.** Throughput measures generation speed, not finished answers. "Generation req/s" counts capped replies.
- **Three trials or runs per cell.** Ranges are observed min–max, not confidence intervals.
- **One machine, one checkpoint, synthetic tasks** under two agents' real envelopes.
- **oMLX and MTPLX share checkpoint tensors but not runtime dependencies** (different MLX versions, pinned in each study's `provenance.json`).
- **Warm uses each engine's native chat rendering and cache policy,** so it compares deployments, not byte-identical prompts.
- **The quality suite is small.** It can show "no obvious difference" but not "equally accurate in general".
- **The real-agent check is restricted** to a single file-read tool. It doesn't cover full toolsets or a GUI.
- **oMLX speculation counters come from INFO logs** that can miss request IDs at trial boundaries.

## Suggested post outline

1. **Hook (#0).** Two agents and one loaded model, yet they take turns. Ollama 0.40.16 serializes. A short probe shows oMLX overlapping two replies, yet MTPLX still finishes the pair first.
2. **Explainer.** Batching works across conversations; speculation works within one. The standard explanation, that prefill is compute-bound and decode is bandwidth-bound, presented as the likely mechanism rather than something measured here.
3. **Cold result.** With full ~20K-token prompts every time, batching hurts and serial MTPLX MTP narrowly wins. Mention the single-client oMLX MTP twist.
4. **Warm result.** With prefix caching, batched oMLX finishes about 1.74× faster, and MTP adds nothing on top of batching.
5. **Side quests.** The dropped tool schemas from the diagnostic pass and Ollama's cache leak that stopped #1, native kernels (#2), and the MTP repair with its norm-convention twist (#3/#3b).
6. **Caveats.** Same quality, Ollama's different weights, the 512-token cap, three runs.
