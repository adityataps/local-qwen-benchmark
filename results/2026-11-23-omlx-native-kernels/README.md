# Qwen serving remeasurement

This completed study compares oMLX AR with optional native kernels absent versus built. Both use oMLX 0.8.2, the same existing dependencies and the same checkpoint tensor payloads. It is the oMLX kernel comparison within the broader unfinished Ollama/oMLX/MTPLX study. Primary runs replay identical pre-rendered Hermes/OpenClaw prompts over loopback with verified zero prefix reuse.

## Fixed 16-request backlog

| Configuration | Concurrency | Trials | Median makespan (s) | Observed range (s) | Median output tok/s | Cache evidence |
|---|---:|---:|---:|---:|---:|---|
| omlx-ar | 1 | 3 | 719.54 | 718.58–720.59 | 11.39 | cold |
| omlx-ar | 2 | 3 | 805.33 | 791.32–836.89 | 9.84 | cold |
| omlx-ar | 4 | 3 | 796.74 | 795.94–805.84 | 10.28 | cold |
| oMLX AR (native kernels built) | 1 | 3 | 542.96 | 542.95–543.08 | 15.09 | cold |
| oMLX AR (native kernels built) | 2 | 3 | 633.99 | 628.02–647.36 | 12.92 | cold |
| oMLX AR (native kernels built) | 4 | 3 | 646.69 | 643.41–653.20 | 12.67 | cold |

Makespan includes queueing and the terminal stream event. Output tok/s counts actual generated tokens; the performance tasks intentionally use a 512-token cap. Three repetitions support observed spread, not reliable p95 estimates.

## Matched single-request latency and speed

| Configuration | Prompt profile | Requests | Median input tokens | Median TTFT (s) | Median stream decode tok/s (approx.) |
|---|---|---:|---:|---:|---:|
| omlx-ar | hermes | 5 | 16692.00 | 31.06 | 47.63 |
| omlx-ar | openclaw | 5 | 20020.00 | 37.72 | 47.61 |
| omlx-ar | plain | 5 | 140.00 | 0.45 | 51.51 |
| oMLX AR (native kernels built) | hermes | 5 | 16692.00 | 21.07 | 47.89 |
| oMLX AR (native kernels built) | openclaw | 5 | 20020.00 | 25.70 | 47.80 |
| oMLX AR (native kernels built) | plain | 5 | 140.00 | 0.45 | 51.62 |

These baselines use identical synthetic task text under each envelope. Stream decode rate uses usage token counts and first/last generated chunks; provider counters and chunk gaps remain in the raw data. Queue-inclusive backlog latency is in the notebook tables.

## Warm-prefix chat replay

- omlx-ar; concurrency 1: 183.48 s, 44.65 tok/s; observed cache reused.
- omlx-ar; concurrency 2: 123.48 s, 66.34 tok/s; observed cache reused.
- omlx-ar; concurrency 4: 88.67 s, 92.39 tok/s; observed cache reused.
- oMLX AR (native kernels built); concurrency 1: 184.22 s, 44.47 tok/s; observed cache reused.
- oMLX AR (native kernels built); concurrency 2: 127.89 s, 64.06 tok/s; observed cache reused.
- oMLX AR (native kernels built); concurrency 4: 88.07 s, 93.02 tok/s; observed cache reused.

This secondary phase uses each server’s chat rendering and prefix cache. It is a deployment comparison; prompt rendering may differ.

## Objective answer checks

- omlx-ar, concurrency 1, hermes: 14/16 exact/JSON checks passed.
- omlx-ar, concurrency 1, openclaw: 15/16 exact/JSON checks passed.
- omlx-ar, concurrency 4, hermes: 2/2 exact/JSON checks passed.
- omlx-ar, concurrency 4, openclaw: 2/2 exact/JSON checks passed.
- oMLX AR (native kernels built), concurrency 1, hermes: 14/16 exact/JSON checks passed.
- oMLX AR (native kernels built), concurrency 1, openclaw: 15/16 exact/JSON checks passed.
- oMLX AR (native kernels built), concurrency 4, hermes: 2/2 exact/JSON checks passed.
- oMLX AR (native kernels built), concurrency 4, openclaw: 2/2 exact/JSON checks passed.

## Claude correctness scores

Judge: claude-sonnet-5-5; recorded cost $0.1341; 39/39 unique judgments completed; 0 candidate answers withheld by the local privacy screen.
- omlx-ar, concurrency 1, hermes: mean correctness 3.50/4 across 8 answers.
- omlx-ar, concurrency 1, openclaw: mean correctness 3.38/4 across 8 answers.
- omlx-ar, concurrency 4, hermes: mean correctness 3.00/4 across 2 answers.
- omlx-ar, concurrency 4, openclaw: mean correctness 3.00/4 across 2 answers.
- oMLX AR (native kernels built), concurrency 1, hermes: mean correctness 3.38/4 across 8 answers.
- oMLX AR (native kernels built), concurrency 1, openclaw: mean correctness 4.00/4 across 8 answers.
- oMLX AR (native kernels built), concurrency 4, hermes: mean correctness 2.50/4 across 2 answers.
- oMLX AR (native kernels built), concurrency 4, openclaw: mean correctness 2.50/4 across 2 answers.

## Output agreement

- omlx-ar versus omlx-ar-native: 34/56 quality responses match exactly. Exact agreement is separate from correctness.
- omlx-ar, concurrency 1 versus 4: 4/8 matched quality outputs agree exactly; fresh engines and identical prompt bytes.
- oMLX AR (native kernels built), concurrency 1 versus 4: 4/8 matched quality outputs agree exactly; fresh engines and identical prompt bytes.

Full prompts, raw events, cache evidence, startup timing, host telemetry, truncation and errors remain in the local run directories. The Claude rubric inspects code; it does not execute generated code. This small synthetic suite does not establish general model accuracy.
