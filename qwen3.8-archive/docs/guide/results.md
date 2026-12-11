# Results tables

These tables are copied from the committed result READMEs, with readable configuration names (see the [glossary](README.md#glossary)). Each one is the final version of its measurement: warm numbers come from the three-run [warm replication](../../results/2026-11-24-warm-replication/README.md), not the single warm run in the [final comparison](../../results/2026-11-24-final-comparison/README.md). For what the numbers mean, read [Findings](findings.md).

Across all tables, **ranges** are the observed minimum–maximum over trials or runs, not confidence intervals. In the backlog tables, **output tok/s ≈ 8192 ÷ makespan**, because nearly every reply hit the 512-token cap ([How to read the numbers](README.md#how-to-read-the-numbers)).

## Cold backlog

Source: [final comparison](../../results/2026-11-24-final-comparison/README.md#cold-fixed-16-request-backlog) (#4). All 16 jobs, full prompt reprocessed every time, identical bytes for every engine.

How to read: lower makespan and higher tok/s are better. Compare across client counts within one engine to see whether batching helps (it doesn't, cold).

| Configuration | Clients | Trials | Median makespan (s) | Observed range (s) | Output tok/s | Generation req/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MTPLX AR (serial) | 1 | 3 | 638.58 | 638.34–639.12 | 12.83 | 0.0251 |
| MTPLX AR (serial) | 2 | 3 | 638.43 | 638.13–638.93 | 12.83 | 0.0251 |
| MTPLX AR (serial) | 4 | 3 | 638.73 | 638.06–638.85 | 12.83 | 0.0250 |
| MTPLX MTP (serial) | 1 | 3 | 580.64 | 580.08–583.54 | 14.11 | 0.0276 |
| MTPLX MTP (serial) | 2 | 3 | 580.05 | 579.83–580.77 | 14.12 | 0.0276 |
| MTPLX MTP (serial) | 4 | 3 | 582.60 | 581.05–583.51 | 14.06 | 0.0275 |
| Ollama (as installed) | 1 | 3 | 670.82 | 668.93–727.87 | 12.21 | 0.0239 |
| Ollama (as installed) | 2 | 3 | 671.59 | 669.39–727.67 | 12.20 | 0.0238 |
| Ollama (as installed) | 4 | 3 | 670.83 | 668.63–728.28 | 12.21 | 0.0239 |
| oMLX AR (batched) | 1 | 3 | 545.50 | 532.97–545.72 | 15.01 | 0.0293 |
| oMLX AR (batched) | 2 | 3 | 649.59 | 632.27–654.55 | 12.61 | 0.0246 |
| oMLX AR (batched) | 4 | 3 | 649.93 | 640.92–654.84 | 12.60 | 0.0246 |
| oMLX MTP (batched) | 1 | 3 | 518.72 | 511.74–521.44 | 15.71 | 0.0308 |
| oMLX MTP (batched) | 2 | 3 | 638.78 | 619.66–641.94 | 12.82 | 0.0250 |
| oMLX MTP (batched) | 4 | 3 | 642.85 | 632.31–643.89 | 12.74 | 0.0249 |

![Cold backlog comparison](../../results/2026-11-24-final-comparison/throughput.png)

## Queue-inclusive time to first token

Source: [final comparison](../../results/2026-11-24-final-comparison/README.md#queue-inclusive-time-to-first-visible-token) (#4), same cold backlog runs.

How to read: the median wait until a job's first visible token, including time spent queued behind other jobs. The median job waits for about half the backlog to go first, so these values sit near half the makespan.

| Configuration | Clients | Median of trial medians (s) | Observed trial-median range (s) |
| --- | ---: | ---: | ---: |
| MTPLX AR (serial) | 1 | 324.77 | 324.61–325.10 |
| MTPLX AR (serial) | 2 | 324.65 | 324.48–325.03 |
| MTPLX AR (serial) | 4 | 324.79 | 324.22–324.90 |
| MTPLX MTP (serial) | 1 | 298.00 | 297.98–299.29 |
| MTPLX MTP (serial) | 2 | 297.70 | 297.14–297.86 |
| MTPLX MTP (serial) | 4 | 298.21 | 298.07–298.65 |
| Ollama (as installed) | 1 | 342.45 | 341.96–399.43 |
| Ollama (as installed) | 2 | 342.89 | 341.66–397.76 |
| Ollama (as installed) | 4 | 342.98 | 341.09–399.16 |
| oMLX AR (batched) | 1 | 277.92 | 266.77–279.06 |
| oMLX AR (batched) | 2 | 334.18 | 322.36–341.53 |
| oMLX AR (batched) | 4 | 326.20 | 325.14–336.36 |
| oMLX MTP (batched) | 1 | 265.73 | 259.31–268.21 |
| oMLX MTP (batched) | 2 | 327.51 | 317.17–328.46 |
| oMLX MTP (batched) | 4 | 327.48 | 318.03–331.22 |

## Single requests

Source: [final comparison](../../results/2026-11-24-final-comparison/README.md#matched-single-requests) (#4). One request at a time, cold, five requests per row. "plain" is a short prompt without an agent envelope.

How to read: TTFT here is mostly prefill time for the full envelope. Decode tok/s is the speed of one conversation once it starts streaming; this is where MTP shows its gain.

| Configuration | Profile | Requests | Median input tokens | TTFT (s) | Stream decode tok/s, approximate |
| --- | --- | ---: | ---: | ---: | ---: |
| MTPLX AR (serial) | hermes | 5 | 16710 | 24.00 | 38.95 |
| MTPLX AR (serial) | openclaw | 5 | 20037 | 29.36 | 38.72 |
| MTPLX AR (serial) | plain | 5 | 156 | 0.47 | 43.42 |
| MTPLX MTP (serial) | hermes | 5 | 16710 | 24.75 | 60.03 |
| MTPLX MTP (serial) | openclaw | 5 | 20037 | 30.36 | 66.84 |
| MTPLX MTP (serial) | plain | 5 | 156 | 0.49 | 73.36 |
| Ollama (as installed) | hermes | 5 | 16710 | 27.42 | 43.26 |
| Ollama (as installed) | openclaw | 5 | 20037 | 31.62 | 42.36 |
| Ollama (as installed) | plain | 5 | 156 | 0.57 | 52.69 |
| oMLX AR (batched) | hermes | 5 | 16710 | 21.12 | 47.47 |
| oMLX AR (batched) | openclaw | 5 | 20037 | 25.67 | 47.38 |
| oMLX AR (batched) | plain | 5 | 156 | 0.50 | 51.09 |
| oMLX MTP (batched) | hermes | 5 | 16710 | 21.77 | 60.35 |
| oMLX MTP (batched) | openclaw | 5 | 20037 | 26.43 | 62.07 |
| oMLX MTP (batched) | plain | 5 | 156 | 0.52 | 72.51 |

## Hermes + OpenClaw pairs

Source: [final comparison](../../results/2026-11-24-final-comparison/README.md#simultaneous-hermes--openclaw-pairs) (#4). One Hermes and one OpenClaw request start together, cold, five pairs.

How to read: makespan is the time until both finish. The two queued TTFT columns show who went first. Overlap is how many seconds both replies were streaming at once, which is zero for the serial engines.

| Configuration | Pairs | Median makespan (s) | Hermes queued TTFT (s) | OpenClaw queued TTFT (s) | Median generated-window overlap (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| oMLX AR (batched) | 5 | 73.47 | 60.95 | 25.73 | 3.75 |
| oMLX MTP (batched) | 5 | 73.04 | 22.38 | 63.72 | 1.25 |
| MTPLX AR (serial) | 5 | 79.68 | 24.03 | 66.41 | 0.00 |
| MTPLX MTP (serial) | 5 | 71.71 | 62.54 | 30.38 | 0.00 |
| Ollama (as installed) | 5 | 82.88 | 71.11 | 31.62 | 0.00 |

## Warm backlog (three runs)

Source: [warm replication](../../results/2026-11-24-warm-replication/README.md#repeated-native-chat-results) (#5), which includes the original warm run from #4. Prefix cache enabled, each engine's native chat rendering.

How to read: higher tok/s is better, and here batching clearly helps oMLX. Check the last column: a "cold" run means the cache didn't engage, so ignore MTPLX AR at C1 and C2.

| Configuration | Clients | Runs | Median output tok/s | Observed range | Median makespan (s) | Generation req/s | Queued visible TTFT (s) | Cache states by run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MTPLX AR (serial) | 1 | 3 | 12.53 | 12.49–12.56 | 653.92 | 0.0245 | 333.38 | cold=3 |
| MTPLX AR (serial) | 2 | 3 | 13.12 | 12.67–13.12 | 624.63 | 0.0256 | 306.70 | cold=1, reused=2 |
| MTPLX AR (serial) | 4 | 3 | 19.85 | 18.85–19.91 | 412.78 | 0.0388 | 211.92 | reused=3 |
| MTPLX MTP (serial) | 1 | 3 | 53.56 | 53.50–54.15 | 152.95 | 0.1046 | 70.86 | reused=3 |
| MTPLX MTP (serial) | 2 | 3 | 54.34 | 54.34–55.09 | 150.76 | 0.1061 | 69.61 | reused=3 |
| MTPLX MTP (serial) | 4 | 3 | 54.17 | 54.09–54.95 | 151.21 | 0.1058 | 70.38 | reused=3 |
| Ollama (as installed) | 1 | 3 | 37.90 | 37.74–38.08 | 216.13 | 0.0740 | 101.07 | reused=3 |
| Ollama (as installed) | 2 | 3 | 41.76 | 41.25–41.88 | 196.15 | 0.0816 | 91.86 | reused=3 |
| Ollama (as installed) | 4 | 3 | 42.13 | 41.62–42.20 | 194.43 | 0.0823 | 90.34 | reused=3 |
| oMLX AR (batched) | 1 | 3 | 44.64 | 44.31–44.72 | 183.50 | 0.0872 | 89.04 | reused=3 |
| oMLX AR (batched) | 2 | 3 | 64.06 | 62.24–64.06 | 127.87 | 0.1251 | 59.68 | reused=3 |
| oMLX AR (batched) | 4 | 3 | 93.43 | 93.19–93.61 | 87.68 | 0.1825 | 33.70 | reused=3 |
| oMLX MTP (batched) | 1 | 3 | 55.49 | 55.24–55.75 | 147.62 | 0.1084 | 72.58 | reused=3 |
| oMLX MTP (batched) | 2 | 3 | 62.06 | 61.11–62.61 | 131.99 | 0.1212 | 61.50 | reused=3 |
| oMLX MTP (batched) | 4 | 3 | 90.84 | 90.84–91.26 | 90.18 | 0.1774 | 34.74 | reused=3 |

![Three-run cache-enabled throughput](../../results/2026-11-24-warm-replication/throughput.png)

## Serial vs batched

Sources: cold rows from the [final comparison](../../results/2026-11-24-final-comparison/README.md#serial-mtplx-versus-batched-omlx) (#4), warm rows from the [warm replication](../../results/2026-11-24-warm-replication/README.md#serial-versus-batched-strategy) (#5).

How to read: each engine runs the same 16-job backlog at the client count it would really be deployed with: MTPLX at one client (it is serial anyway), oMLX at four. Compare rows within the same workload only.

| Workload | Configuration | Clients | Trials or runs | Median makespan (s) | Output tok/s |
|---|---|---:|---:|---:|---:|
| Cold | MTPLX MTP (serial) | 1 | 3 | 580.64 | 14.11 |
| Cold | oMLX AR (batched) | 4 | 3 | 649.93 | 12.60 |
| Cold | oMLX MTP (batched) | 4 | 3 | 642.85 | 12.74 |
| Warm | MTPLX MTP (serial) | 1 | 3 | 152.95 | 53.56 |
| Warm | oMLX AR (batched) | 4 | 3 | 87.68 | 93.43 |
| Warm | oMLX MTP (batched) | 4 | 3 | 90.18 | 90.84 |

## Answer quality

Source: [final comparison](../../results/2026-11-24-final-comparison/README.md#reference-checks-and-blinded-claude-grading) (#4). Objective checks are exact-integer and JSON answers. Mean correctness is a blinded Claude grade out of 4.

How to read: the C1 rows are the meaningful ones (8 graded answers each). C4 rows hold only 1–2 answers, so a single answer moves the mean a lot. The judge (`claude-sonnet-5-5`) completed 71 unique judgments for $0.2433, and 2 answers were withheld by the privacy screen.

| Configuration | Clients | Profile | Objective passed/checked | Judge scored/eligible | Mean correctness /4 |
| --- | ---: | --- | ---: | ---: | ---: |
| MTPLX AR (serial) | 1 | hermes | 14/16 | 8/8 | 3.62 |
| MTPLX AR (serial) | 1 | openclaw | 15/16 | 8/8 | 3.25 |
| MTPLX AR (serial) | 4 | hermes | 2/2 | 2/2 | 2.50 |
| MTPLX AR (serial) | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| MTPLX MTP (serial) | 1 | hermes | 14/16 | 7/8 | 3.43 |
| MTPLX MTP (serial) | 1 | openclaw | 15/16 | 8/8 | 3.25 |
| MTPLX MTP (serial) | 4 | hermes | 2/2 | 2/2 | 2.50 |
| MTPLX MTP (serial) | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| Ollama (as installed) | 1 | hermes | 16/16 | 8/8 | 3.75 |
| Ollama (as installed) | 1 | openclaw | 16/16 | 8/8 | 3.12 |
| Ollama (as installed) | 4 | hermes | 2/2 | 2/2 | 3.00 |
| Ollama (as installed) | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| oMLX AR (batched) | 1 | hermes | 14/16 | 8/8 | 3.50 |
| oMLX AR (batched) | 1 | openclaw | 15/16 | 8/8 | 3.38 |
| oMLX AR (batched) | 4 | hermes | 2/2 | 2/2 | 2.50 |
| oMLX AR (batched) | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| oMLX MTP (batched) | 1 | hermes | 14/16 | 8/8 | 3.50 |
| oMLX MTP (batched) | 1 | openclaw | 15/16 | 8/8 | 3.38 |
| oMLX MTP (batched) | 4 | hermes | 2/2 | 2/2 | 2.50 |
| oMLX MTP (batched) | 4 | openclaw | 2/2 | 1/2 | 1.00 |

## Speculation counters

Source: [final comparison](../../results/2026-11-24-final-comparison/README.md#speculative-decoding-during-measured-workloads) (#4). Cold rows cover three trials. Warm rows cover the single warm run in #4. Each engine counts differently, so compare within an engine, not across.

### oMLX MTP head (INFO logs)

How to read: "Head accepted/examined" is how many drafted tokens the MTP head got right out of the positions checked. Both numbers fall as clients rise, most sharply when warm, but their ratio stays near two-thirds: under batching, fewer drafts are attempted, and those attempted are not worse. "Server IDs observed/requests" below the full count (as in warm C4, 9/16) means the log missed some requests. The AR rows have MTP off and show dashes.

| Phase | Configuration | Clients | Excerpts/trials | Segments | Server IDs observed/requests | Head accepted/examined | Draft emits | Copy accepted/drafted | Batch activated/parked | Multirow verify traces |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | oMLX AR (batched) | 1 | 3/3 | 0 | 0/48 | — | — | — | 0/0 | 0 |
| Cold | oMLX AR (batched) | 2 | 3/3 | 0 | 0/48 | — | — | — | 0/0 | 0 |
| Cold | oMLX AR (batched) | 4 | 3/3 | 0 | 0/48 | — | — | — | 0/0 | 0 |
| Cold | oMLX MTP (batched) | 1 | 3/3 | 50 | 48/48 | 10656/16308 | 10656 | — | 0/0 | 0 |
| Cold | oMLX MTP (batched) | 2 | 3/3 | 64 | 48/48 | 9219/14132 | 9219 | 0/7 | 9/7 | 0 |
| Cold | oMLX MTP (batched) | 4 | 3/3 | 71 | 48/48 | 7474/11567 | 7492 | 18/28 | 15/9 | 0 |
| Warm chat | oMLX AR (batched) | 1 | 1/1 | 0 | 0/16 | — | — | — | 0/0 | 0 |
| Warm chat | oMLX AR (batched) | 2 | 1/1 | 0 | 0/16 | — | — | — | 0/0 | 0 |
| Warm chat | oMLX AR (batched) | 4 | 1/1 | 0 | 0/16 | — | — | — | 0/0 | 0 |
| Warm chat | oMLX MTP (batched) | 1 | 1/1 | 16 | 16/16 | 3630/5618 | 3632 | 2/7 | 0/0 | 0 |
| Warm chat | oMLX MTP (batched) | 2 | 1/1 | 25 | 16/16 | 317/508 | 317 | — | 5/5 | 0 |
| Warm chat | oMLX MTP (batched) | 4 | 1/1 | 10 | 9/16 | 97/141 | 97 | — | 2/1 | 0 |

### MTPLX MTP head (metrics at trial end)

How to read: each value is the last completed request's counters, at the end of each trial, as a median across trials. It is a sample, not a total. AR rows are zero because speculation is off.

| Phase | Configuration | Clients | Latest counters available/trials | Median head accepted | Median head drafted | Median rejections | Median verify calls | Observed depths |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | MTPLX AR (serial) | 1 | 3/3 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Cold | MTPLX AR (serial) | 2 | 3/3 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Cold | MTPLX AR (serial) | 4 | 3/3 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Cold | MTPLX MTP (serial) | 1 | 3/3 | 270.0 | 723.0 | 200.0 | 241.0 | 3 |
| Cold | MTPLX MTP (serial) | 2 | 3/3 | 291.0 | 661.0 | 176.0 | 221.0 | 3 |
| Cold | MTPLX MTP (serial) | 4 | 3/3 | 265.0 | 738.0 | 211.0 | 247.0 | 3 |
| Warm chat | MTPLX AR (serial) | 1 | 1/1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Warm chat | MTPLX AR (serial) | 2 | 1/1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Warm chat | MTPLX AR (serial) | 4 | 1/1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Warm chat | MTPLX MTP (serial) | 1 | 1/1 | 287.0 | 668.0 | 172.0 | 224.0 | 3 |
| Warm chat | MTPLX MTP (serial) | 2 | 1/1 | 287.0 | 668.0 | 172.0 | 224.0 | 3 |
| Warm chat | MTPLX MTP (serial) | 4 | 1/1 | 287.0 | 668.0 | 172.0 | 224.0 | 3 |

### Ollama's default speculative decoder

How to read: Ollama's own accepted/drafted totals from its request logs. They show that its "AR" configuration really is speculating.

| Phase | Clients | Excerpts with summaries/trials | Logged summaries/requests | Native accepted/drafted |
| --- | ---: | ---: | ---: | ---: |
| Cold | 1 | 3/3 | 48/48 | 10091/14874 |
| Cold | 2 | 3/3 | 48/48 | 10141/15159 |
| Cold | 4 | 3/3 | 48/48 | 10140/15006 |
| Warm chat | 1 | 1/1 | 16/16 | 3444/5177 |
| Warm chat | 2 | 1/1 | 16/16 | 3324/4879 |
| Warm chat | 4 | 1/1 | 16/16 | 3338/4990 |

## Native kernels A/B (Nov 23)

Source: [oMLX native kernels](../../results/2026-11-23-omlx-native-kernels/README.md) (#2). oMLX AR with its optional compiled Metal kernels absent vs built. The norm overlay came later and only affects MTP, so it doesn't matter for these AR rows. This study used older prompt bytes than #4 and #5, so don't mix its numbers with theirs (see [Rows that look odd](findings.md#rows-that-look-odd)).

### Kernel A/B: cold backlog

How to read: native kernels cut a fifth to a quarter off the cold makespan at every client count, and batching still hurts in both builds.

| Configuration | Concurrency | Trials | Median makespan (s) | Observed range (s) | Median output tok/s | Cache evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| oMLX AR, no native kernels | 1 | 3 | 719.54 | 718.58–720.59 | 11.39 | cold |
| oMLX AR, no native kernels | 2 | 3 | 805.33 | 791.32–836.89 | 9.84 | cold |
| oMLX AR, no native kernels | 4 | 3 | 796.74 | 795.94–805.84 | 10.28 | cold |
| oMLX AR, native kernels | 1 | 3 | 542.96 | 542.95–543.08 | 15.09 | cold |
| oMLX AR, native kernels | 2 | 3 | 633.99 | 628.02–647.36 | 12.92 | cold |
| oMLX AR, native kernels | 4 | 3 | 646.69 | 643.41–653.20 | 12.67 | cold |

### Kernel A/B: single requests

How to read: the kernels speed up prefill (TTFT falls from 31.06 to 21.07 s for Hermes) but not decode (about 48 tok/s either way).

| Configuration | Prompt profile | Requests | Median input tokens | Median TTFT (s) | Median stream decode tok/s (approx.) |
| --- | --- | ---: | ---: | ---: | ---: |
| oMLX AR, no native kernels | hermes | 5 | 16692 | 31.06 | 47.63 |
| oMLX AR, no native kernels | openclaw | 5 | 20020 | 37.72 | 47.61 |
| oMLX AR, no native kernels | plain | 5 | 140 | 0.45 | 51.51 |
| oMLX AR, native kernels | hermes | 5 | 16692 | 21.07 | 47.89 |
| oMLX AR, native kernels | openclaw | 5 | 20020 | 25.70 | 47.80 |
| oMLX AR, native kernels | plain | 5 | 140 | 0.45 | 51.62 |

### Kernel A/B: warm replay

How to read: one warm run per row. With the prefix cached, prefill barely matters, so the two builds are about the same.

| Configuration | Clients | Makespan (s) | Output tok/s | Observed cache |
|---|---:|---:|---:|---|
| oMLX AR, no native kernels | 1 | 183.48 | 44.65 | reused |
| oMLX AR, no native kernels | 2 | 123.48 | 66.34 | reused |
| oMLX AR, no native kernels | 4 | 88.67 | 92.39 | reused |
| oMLX AR, native kernels | 1 | 184.22 | 44.47 | reused |
| oMLX AR, native kernels | 2 | 127.89 | 64.06 | reused |
| oMLX AR, native kernels | 4 | 88.07 | 93.02 | reused |

### Kernel A/B: answer quality

How to read: objective checks were identical for both builds. Claude scores move in both directions and rest on 8 answers (C1) or 2 (C4), too few to separate the builds. Judge cost was $0.1341 for 39 judgments.

| Configuration | Clients | Profile | Objective passed/checked | Mean correctness /4 |
|---|---:|---|---:|---:|
| oMLX AR, no native kernels | 1 | hermes | 14/16 | 3.50 |
| oMLX AR, no native kernels | 1 | openclaw | 15/16 | 3.38 |
| oMLX AR, no native kernels | 4 | hermes | 2/2 | 3.00 |
| oMLX AR, no native kernels | 4 | openclaw | 2/2 | 3.00 |
| oMLX AR, native kernels | 1 | hermes | 14/16 | 3.38 |
| oMLX AR, native kernels | 1 | openclaw | 15/16 | 4.00 |
| oMLX AR, native kernels | 4 | hermes | 2/2 | 2.50 |
| oMLX AR, native kernels | 4 | openclaw | 2/2 | 2.50 |

## MTP repair and norm fix

The two-step repair that got oMLX's MTP head working. [Background](background.md#getting-mtp-working-in-omlx) explains what went wrong.

### Metadata repair (#3): loads, zero accepted

Source: [MTP metadata repair](../../results/2026-11-23-omlx-mtp-repair/README.md) (#3). Short synthetic checks, 8 requests per row.

How to read: with six quantization overrides the MTP head loads and answers stay correct (6/6 checks), but "Accepted" is 0 in every MTP row. The head drafted tokens and the verifier rejected all of them.

| Mode | Concurrency | Requests | Objective checks | Drafted | Accepted | Draft counters observed in workload |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ar | 1 | 8/8 | 6/6 | 0 | 0 | False |
| ar | 2 | 8/8 | 6/6 | 0 | 0 | False |
| ar | 4 | 8/8 | 6/6 | 0 | 0 | False |
| mtp | 1 | 8/8 | 6/6 | 69 | 0 | True |
| mtp | 2 | 8/8 | 6/6 | 36 | 0 | True |
| mtp | 4 | 8/8 | 6/6 | 23 | 0 | True |

### Norm fix (#3b): drafts accepted

Source: [final comparison, norm diagnostic](../../results/2026-11-24-final-comparison/README.md#mtp-norm-convention-diagnostic). Similar short checks after correcting two MTP input norms (256-token probes here; #3 used a 128-token cap). The run used DEBUG logging, so its timings aren't speed results.

How to read: accepted head tokens go from zero to hundreds. "Explicit multirow head acceptance" = True at C2 and C4 means drafts were accepted while several requests were batched together.

| Mode | Clients | Strict checks | Accepted head tokens | Draft emits (head or context copy) | Explicit multirow head acceptance |
| --- | ---: | ---: | ---: | ---: | --- |
| ar | 1 | 6/6 | 0 | 0 | False |
| ar | 2 | 6/6 | 0 | 0 | False |
| ar | 4 | 6/6 | 0 | 0 | False |
| mtp | 1 | 6/6 | 319 | 319 | False |
| mtp | 2 | 6/6 | 278 | 278 | True |
| mtp | 4 | 6/6 | 268 | 268 | True |

## Real-agent check

A restricted integration test: the real Hermes and OpenClaw CLIs, limited to a file-reading tool, run against the production MTPLX service at the same time. It checks that the setup works, not how fast it is.

### First attempt (#4): failed

Source: [final comparison](../../results/2026-11-24-final-comparison/README.md#actual-agent-tool-round-trip).

How to read: OpenClaw never reached the model (0 requests). It had automatically enabled Tool Search and an extra `skills_read` grant, which didn't fit the read-only setup. Hermes returned the right value but still didn't pass the round-trip check.

| Framework | Tool round trip passed | Exact final fixture value | LLM requests | Requests carrying tool results |
| --- | --- | --- | ---: | ---: |
| hermes | False | True | 3 | 1 |
| openclaw | False | False | 0 | 0 |

### Rerun (#5): passed

Source: [warm replication](../../results/2026-11-24-warm-replication/README.md#restricted-actual-agent-rerun).

How to read: both agents returned their exact fixture, each with one tool round trip, and no schemas were rejected. Their first model requests were dispatched 0.096 ms apart.

| Framework | Exact fixture returned | Model requests | Requests carrying tool results | Rejected tool schemas |
| --- | --- | ---: | ---: | ---: |
| hermes | True | 2 | 1 | 0 |
| openclaw | True | 2 | 1 | 0 |
