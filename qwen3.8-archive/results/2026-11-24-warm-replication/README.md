# Cache-enabled replay: three repetitions and real-agent validation

This follow-up adds two new runs to the original November 24 replay. The completed cold matrix and answer-quality study remain unchanged. Each run processes the same 16-job mixture of eight Hermes and eight OpenClaw envelopes at client concurrency 1/2/4. The engine block order rotates between runs; the original C1/C2/C4 order and cache carryover within each block are retained.

## Repeated native-chat results

| Configuration | Clients | Runs | Median output tok/s | Observed range | Median makespan (s) | Generation req/s | Queued visible TTFT (s) | Cache states by run |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| MTPLX AR (serial) | 1 | 3 | 12.53 | 12.49–12.56 | 653.92 | 0.0245 | 333.38 | cold=3 |
| MTPLX AR (serial) | 2 | 3 | 13.12 | 12.67–13.12 | 624.63 | 0.0256 | 306.70 | cold=1, reused=2 |
| MTPLX AR (serial) | 4 | 3 | 19.85 | 18.85–19.91 | 412.78 | 0.0388 | 211.92 | reused=3 |
| MTPLX MTP depth 3 (serial) | 1 | 3 | 53.56 | 53.50–54.15 | 152.95 | 0.1046 | 70.86 | reused=3 |
| MTPLX MTP depth 3 (serial) | 2 | 3 | 54.34 | 54.34–55.09 | 150.76 | 0.1061 | 69.61 | reused=3 |
| MTPLX MTP depth 3 (serial) | 4 | 3 | 54.17 | 54.09–54.95 | 151.21 | 0.1058 | 70.38 | reused=3 |
| Ollama default speculation (different weights) | 1 | 3 | 37.90 | 37.74–38.08 | 216.13 | 0.0740 | 101.07 | reused=3 |
| Ollama default speculation (different weights) | 2 | 3 | 41.76 | 41.25–41.88 | 196.15 | 0.0816 | 91.86 | reused=3 |
| Ollama default speculation (different weights) | 4 | 3 | 42.13 | 41.62–42.20 | 194.43 | 0.0823 | 90.34 | reused=3 |
| oMLX AR, native + norm overlay | 1 | 3 | 44.64 | 44.31–44.72 | 183.50 | 0.0872 | 89.04 | reused=3 |
| oMLX AR, native + norm overlay | 2 | 3 | 64.06 | 62.24–64.06 | 127.87 | 0.1251 | 59.68 | reused=3 |
| oMLX AR, native + norm overlay | 4 | 3 | 93.43 | 93.19–93.61 | 87.68 | 0.1825 | 33.70 | reused=3 |
| oMLX MTP, native + norm overlay | 1 | 3 | 55.49 | 55.24–55.75 | 147.62 | 0.1084 | 72.58 | reused=3 |
| oMLX MTP, native + norm overlay | 2 | 3 | 62.06 | 61.11–62.61 | 131.99 | 0.1212 | 61.50 | reused=3 |
| oMLX MTP, native + norm overlay | 4 | 3 | 90.84 | 90.84–91.26 | 90.18 | 0.1774 | 34.74 | reused=3 |

![Three-run cache-enabled throughput](throughput.png)

Ranges are observed minima/maxima, not confidence intervals. TTFT is the median of per-trial medians and includes queueing from the fixed backlog. The request rate counts successful capped generations, rather than necessarily complete answers. Actual token counts, truncation, stream rates, input lengths, per-request cache counters, scoped speculative-decoding counters and host telemetry remain in `measurements.json`.

Cache-enabled describes the requested policy. Non-reuse and unavailable counter states are retained, and cannot be described as verified warm reuse. Native rendering and cache policies differ across engines; this is a practical deployment comparison. C1/C2/C4 are not independent cache resets.

## Serial versus batched strategy

| Strategy | Clients | Median output tok/s | Median makespan (s) |
|---|---:|---:|---:|
| MTPLX MTP depth 3 (serial) | 1 | 53.56 | 152.95 |
| oMLX AR, native + norm overlay | 4 | 93.43 | 87.68 |
| oMLX MTP, native + norm overlay | 4 | 90.84 | 90.18 |

These are operating points for the same backlog. Consult observed cache states above before attributing the difference to scheduling or speculation alone. oMLX and MTPLX share checkpoint payloads but have different runtime dependencies. Ollama retains its installed speculative decoder and different NVFP4/MXFP8 weights.

## Restricted actual-agent rerun

Status: **complete**. Both real CLI frameworks use their sole file-reading tool on separate synthetic fixtures against restored production MTPLX. Their first model-request dispatches are synchronized by a barrier.

| Framework | Exact fixture returned | Model requests | Requests carrying tool results | Rejected tool schemas |
|---|---|---:|---:|---:|
| hermes | True | 2 | 1 | 0 |
| openclaw | True | 2 | 1 | 0 |

First model-request dispatch gap: 0.096 ms. Protected configuration hashes unchanged: True. This establishes concurrent submissions and successful tool round trips; MTPLX still schedules generation serially. It is not a performance ranking, full-toolset or GUI validation.

The earlier failed probe remains in the original snapshot. OpenClaw automatically enabled Tool Search controls and implicitly granted `skills_read` alongside `read`. Run-only overrides disable Tool Search and explicitly deny `skills_read`; the relay allowlist was not loosened, and production configuration files were not edited.

## Evidence and limits

The three runs contain 45 measured conditions and 720 requests; only 30 conditions/480 requests are new. Frozen source, prompt/task hashes, request payloads, priming, runtime/checkpoint/kernel/overlay proof, complete checkpoints, host telemetry and service-restoration receipts are reconciled before export. Engine order and receipt hashes are recorded in `provenance.json`. The original frozen timing harness is reused.

[Original cold comparison and blinded Claude answer evaluation](../2026-11-24-final-comparison/README.md). No additional cloud judgments were purchased. This small accuracy suite does not establish broad accuracy superiority. Raw agent prompts, tool messages, generated answers, process paths and credential material remain outside Git.
