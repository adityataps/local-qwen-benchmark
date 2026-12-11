# Incomplete four-engine run

**Diagnostic partial results; the planned repetitions and evaluations did not finish.** The run stopped when the installed Ollama reused thousands of prefix tokens in a purported cold-prefix condition. Its invalid condition is excluded from the validated tables. These measurements do not establish a final ranking, and the oMLX configuration here had no optional native kernels.

**PARTIAL RESULTS — the full timing/evaluation pipeline has not completed.**

Primary tests replay identical pre-rendered Hermes/OpenClaw prompts over loopback. oMLX and MTPLX share tensor payloads. Ollama uses different weights (NVFP4/MXFP8) and its installed default speculative decoder, so its numbers compare practical configurations. The legacy internal ID ollama-ar does not mean speculation is disabled. Ollama header-only reuse of up to four tokens is labelled separately; longer reuse invalidates a primary trial.

## Fixed 16-request backlog

| Configuration | Concurrency | Trials | Median makespan (s) | Observed range (s) | Median output tok/s | Cache evidence |
|---|---:|---:|---:|---:|---:|---|
| mtplx-ar | 1 | 1 | 635.86 | 635.86–635.86 | 12.88 | cold |
| mtplx-ar | 2 | 1 | 635.68 | 635.68–635.68 | 12.89 | cold |
| mtplx-ar | 4 | 1 | 636.55 | 636.55–636.55 | 12.87 | cold |
| mtplx-mtp | 1 | 1 | 579.21 | 579.21–579.21 | 14.14 | cold |
| mtplx-mtp | 2 | 1 | 579.37 | 579.37–579.37 | 14.14 | cold |
| mtplx-mtp | 4 | 1 | 581.21 | 581.21–581.21 | 14.09 | cold |
| omlx-ar | 1 | 1 | 718.66 | 718.66–718.66 | 11.40 | cold |
| omlx-ar | 2 | 1 | 794.02 | 794.02–794.02 | 10.32 | cold |
| omlx-ar | 4 | 1 | 791.14 | 791.14–791.14 | 10.35 | cold |

Makespan includes queueing and the terminal stream event. Output tok/s counts actual generated tokens; the performance tasks intentionally use a 512-token cap. Three repetitions support observed spread, not reliable p95 estimates.

## Matched single-request latency and speed

| Configuration | Prompt profile | Requests | Median input tokens | Median TTFT (s) | Median stream decode tok/s (approx.) |
|---|---|---:|---:|---:|---:|
| mtplx-ar | hermes | 2 | 16692.00 | 23.88 | 38.97 |
| mtplx-ar | openclaw | 2 | 20020.00 | 29.26 | 38.83 |
| mtplx-ar | plain | 2 | 140.00 | 0.43 | 43.48 |
| mtplx-mtp | hermes | 2 | 16692.00 | 24.63 | 60.09 |
| mtplx-mtp | openclaw | 2 | 20020.00 | 30.25 | 64.76 |
| mtplx-mtp | plain | 2 | 140.00 | 0.44 | 70.89 |
| omlx-ar | hermes | 2 | 16692.00 | 31.13 | 47.60 |
| omlx-ar | openclaw | 2 | 20020.00 | 37.44 | 47.48 |
| omlx-ar | plain | 2 | 140.00 | 0.45 | 51.29 |

These baselines use identical synthetic task text under each envelope. Stream decode rate uses usage token counts and first/last generated chunks; provider counters and chunk gaps remain in the raw data. Queue-inclusive backlog latency is in the notebook tables.

## Warm-prefix chat replay


This secondary phase uses each server’s chat rendering and prefix cache. It is a deployment comparison; prompt rendering may differ.

## Objective answer checks


## Claude correctness scores

Claude grading has not completed.

## Output agreement


Full prompts, raw events, cache evidence, startup timing, host telemetry, truncation and errors remain in the local run directories. The Claude rubric inspects code; it does not execute generated code. This small synthetic suite does not establish general model accuracy.
