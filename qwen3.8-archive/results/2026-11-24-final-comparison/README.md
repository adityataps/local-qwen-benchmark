# Local Qwen: final serving comparison

Completed November 24 study on the 128 GiB M4 Max Mac Studio. The fixed backlog contains eight Hermes and eight OpenClaw prompt envelopes. Cold-prefix requests use identical rendered bytes across configurations, including tool schemas, with post-template cache isolation. Warm replay is a separate cache-enabled native-chat deployment comparison.

oMLX and MTPLX share checkpoint tensor payloads. Both native oMLX modes use the same explicit norm-convention overlay and existing native kernels. MTPLX uses serial scheduling in both AR and depth-3 MTP modes. Ollama uses its installed default speculative decoder and a different NVFP4/MXFP8 package. Its legacy ID `ollama-ar` does not mean speculation is off. Runtime dependency versions differ and are pinned in provenance.

## Cold fixed 16-request backlog

| Configuration | Clients | Trials | Median makespan (s) | Observed range (s) | Output tok/s | Generation req/s |
|---|---:|---:|---:|---:|---:|---:|
| MTPLX AR (serial) | 1 | 3 | 638.58 | 638.34–639.12 | 12.83 | 0.0251 |
| MTPLX AR (serial) | 2 | 3 | 638.43 | 638.13–638.93 | 12.83 | 0.0251 |
| MTPLX AR (serial) | 4 | 3 | 638.73 | 638.06–638.85 | 12.83 | 0.0250 |
| MTPLX MTP depth 3 (serial) | 1 | 3 | 580.64 | 580.08–583.54 | 14.11 | 0.0276 |
| MTPLX MTP depth 3 (serial) | 2 | 3 | 580.05 | 579.83–580.77 | 14.12 | 0.0276 |
| MTPLX MTP depth 3 (serial) | 4 | 3 | 582.60 | 581.05–583.51 | 14.06 | 0.0275 |
| Ollama default speculation (different weights) | 1 | 3 | 670.82 | 668.93–727.87 | 12.21 | 0.0239 |
| Ollama default speculation (different weights) | 2 | 3 | 671.59 | 669.39–727.67 | 12.20 | 0.0238 |
| Ollama default speculation (different weights) | 4 | 3 | 670.83 | 668.63–728.28 | 12.21 | 0.0239 |
| oMLX AR, native + norm overlay | 1 | 3 | 545.50 | 532.97–545.72 | 15.01 | 0.0293 |
| oMLX AR, native + norm overlay | 2 | 3 | 649.59 | 632.27–654.55 | 12.61 | 0.0246 |
| oMLX AR, native + norm overlay | 4 | 3 | 649.93 | 640.92–654.84 | 12.60 | 0.0246 |
| oMLX MTP, native + norm overlay | 1 | 3 | 518.72 | 511.74–521.44 | 15.71 | 0.0308 |
| oMLX MTP, native + norm overlay | 2 | 3 | 638.78 | 619.66–641.94 | 12.82 | 0.0250 |
| oMLX MTP, native + norm overlay | 4 | 3 | 642.85 | 632.31–643.89 | 12.74 | 0.0249 |

![Cold backlog comparison](throughput.png)

Makespan includes queueing, prefill, generation and the terminal stream event. Output tok/s counts actual generated tokens. Generation requests include capped replies; they are not all complete answers. The performance budget is 512 output tokens, and truncation is retained. Ranges are observed extrema from three trials, not confidence intervals or p95 estimates.

## Queue-inclusive time to first visible token

| Configuration | Clients | Median of trial medians (s) | Observed trial-median range (s) |
|---|---:|---:|---:|
| MTPLX AR (serial) | 1 | 324.77 | 324.61–325.10 |
| MTPLX AR (serial) | 2 | 324.65 | 324.48–325.03 |
| MTPLX AR (serial) | 4 | 324.79 | 324.22–324.90 |
| MTPLX MTP depth 3 (serial) | 1 | 298.00 | 297.98–299.29 |
| MTPLX MTP depth 3 (serial) | 2 | 297.70 | 297.14–297.86 |
| MTPLX MTP depth 3 (serial) | 4 | 298.21 | 298.07–298.65 |
| Ollama default speculation (different weights) | 1 | 342.45 | 341.96–399.43 |
| Ollama default speculation (different weights) | 2 | 342.89 | 341.66–397.76 |
| Ollama default speculation (different weights) | 4 | 342.98 | 341.09–399.16 |
| oMLX AR, native + norm overlay | 1 | 277.92 | 266.77–279.06 |
| oMLX AR, native + norm overlay | 2 | 334.18 | 322.36–341.53 |
| oMLX AR, native + norm overlay | 4 | 326.20 | 325.14–336.36 |
| oMLX MTP, native + norm overlay | 1 | 265.73 | 259.31–268.21 |
| oMLX MTP, native + norm overlay | 2 | 327.51 | 317.17–328.46 |
| oMLX MTP, native + norm overlay | 4 | 327.48 | 318.03–331.22 |

## Matched single requests

| Configuration | Profile | Requests | Median input tokens | TTFT (s) | Stream decode tok/s, approximate |
|---|---|---:|---:|---:|---:|
| MTPLX AR (serial) | hermes | 5 | 16710 | 24.00 | 38.95 |
| MTPLX AR (serial) | openclaw | 5 | 20037 | 29.36 | 38.72 |
| MTPLX AR (serial) | plain | 5 | 156 | 0.47 | 43.42 |
| MTPLX MTP depth 3 (serial) | hermes | 5 | 16710 | 24.75 | 60.03 |
| MTPLX MTP depth 3 (serial) | openclaw | 5 | 20037 | 30.36 | 66.84 |
| MTPLX MTP depth 3 (serial) | plain | 5 | 156 | 0.49 | 73.36 |
| Ollama default speculation (different weights) | hermes | 5 | 16710 | 27.42 | 43.26 |
| Ollama default speculation (different weights) | openclaw | 5 | 20037 | 31.62 | 42.36 |
| Ollama default speculation (different weights) | plain | 5 | 156 | 0.57 | 52.69 |
| oMLX AR, native + norm overlay | hermes | 5 | 16710 | 21.12 | 47.47 |
| oMLX AR, native + norm overlay | openclaw | 5 | 20037 | 25.67 | 47.38 |
| oMLX AR, native + norm overlay | plain | 5 | 156 | 0.50 | 51.09 |
| oMLX MTP, native + norm overlay | hermes | 5 | 16710 | 21.77 | 60.35 |
| oMLX MTP, native + norm overlay | openclaw | 5 | 20037 | 26.43 | 62.07 |
| oMLX MTP, native + norm overlay | plain | 5 | 156 | 0.52 | 72.51 |

Decode rates use usage counts and first/last streamed content chunks. Chunks can contain multiple tokens; these are not exact token-level interarrival rates.

## Simultaneous Hermes + OpenClaw pairs

| Configuration | Pairs | Median makespan (s) | Hermes queued TTFT (s) | OpenClaw queued TTFT (s) | Median generated-window overlap (s) |
|---|---:|---:|---:|---:|---:|
| oMLX AR, native + norm overlay | 5 | 73.47 | 60.95 | 25.73 | 3.75 |
| oMLX MTP, native + norm overlay | 5 | 73.04 | 22.38 | 63.72 | 1.25 |
| MTPLX AR (serial) | 5 | 79.68 | 24.03 | 66.41 | 0.00 |
| MTPLX MTP depth 3 (serial) | 5 | 71.71 | 62.54 | 30.38 | 0.00 |
| Ollama default speculation (different weights) | 5 | 82.88 | 71.11 | 31.62 | 0.00 |

The pair requests start together under different agent envelopes. Window overlap describes streamed response windows, not continuous simultaneous GPU execution. Plain/plain and homogeneous Hermes/Hermes and OpenClaw/OpenClaw controls are retained in the snapshot and notebook.

## Cache-enabled chat replay

| Configuration | Clients | Makespan (s) | Output tok/s | Observed cache state |
|---|---:|---:|---:|---|
| MTPLX AR (serial) | 1 | 655.67 | 12.49 | cold |
| MTPLX AR (serial) | 2 | 624.63 | 13.12 | reused |
| MTPLX AR (serial) | 4 | 412.78 | 19.85 | reused |
| MTPLX MTP depth 3 (serial) | 1 | 153.12 | 53.50 | reused |
| MTPLX MTP depth 3 (serial) | 2 | 150.76 | 54.34 | reused |
| MTPLX MTP depth 3 (serial) | 4 | 151.21 | 54.17 | reused |
| Ollama default speculation (different weights) | 1 | 217.07 | 37.74 | reused |
| Ollama default speculation (different weights) | 2 | 198.61 | 41.25 | reused |
| Ollama default speculation (different weights) | 4 | 196.85 | 41.62 | reused |
| oMLX AR, native + norm overlay | 1 | 184.88 | 44.31 | reused |
| oMLX AR, native + norm overlay | 2 | 127.87 | 64.06 | reused |
| oMLX AR, native + norm overlay | 4 | 87.91 | 93.19 | reused |
| oMLX MTP, native + norm overlay | 1 | 148.29 | 55.24 | reused |
| oMLX MTP, native + norm overlay | 2 | 130.84 | 62.61 | reused |
| oMLX MTP, native + norm overlay | 4 | 90.18 | 90.84 | reused |

![Cache-enabled comparison](warm-throughput.png)

One repetition per condition. Caches are enabled and prefixes primed; the observed counter state determines whether reuse occurred. Native chat rendering and retained cache policies can differ across servers. These rows are not pooled with the cold raw-prompt study.

## Serial MTPLX versus batched oMLX

| Workload | Configuration | Clients | Trials | Median makespan (s) | Output tok/s |
|---|---|---:|---:|---:|---:|
| Cold raw prompts | MTPLX MTP depth 3 (serial) | 1 | 3 | 580.64 | 14.11 |
| Cold raw prompts | oMLX AR, native + norm overlay | 4 | 3 | 649.93 | 12.60 |
| Cold raw prompts | oMLX MTP, native + norm overlay | 4 | 3 | 642.85 | 12.74 |
| Cache-enabled chat | MTPLX MTP depth 3 (serial) | 1 | 1 | 153.12 | 53.50 |
| Cache-enabled chat | oMLX AR, native + norm overlay | 4 | 1 | 87.91 | 93.19 |
| Cache-enabled chat | oMLX MTP, native + norm overlay | 4 | 1 | 90.18 | 90.84 |

Each strategy processes the same fixed 16-job backlog. The table selects the serial single-client operating point and four-client batching; the full matrix above also includes two clients and single-client oMLX. Cold and cache-enabled rows answer different deployment questions.

## Reference checks and blinded Claude grading

| Configuration | Clients | Profile | Objective passed/checked | Judge scored/eligible | Mean correctness /4 |
|---|---:|---|---:|---:|---:|
| MTPLX AR (serial) | 1 | hermes | 14/16 | 8/8 | 3.62 |
| MTPLX AR (serial) | 1 | openclaw | 15/16 | 8/8 | 3.25 |
| MTPLX AR (serial) | 4 | hermes | 2/2 | 2/2 | 2.50 |
| MTPLX AR (serial) | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| MTPLX MTP depth 3 (serial) | 1 | hermes | 14/16 | 7/8 | 3.43 |
| MTPLX MTP depth 3 (serial) | 1 | openclaw | 15/16 | 8/8 | 3.25 |
| MTPLX MTP depth 3 (serial) | 4 | hermes | 2/2 | 2/2 | 2.50 |
| MTPLX MTP depth 3 (serial) | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| Ollama default speculation (different weights) | 1 | hermes | 16/16 | 8/8 | 3.75 |
| Ollama default speculation (different weights) | 1 | openclaw | 16/16 | 8/8 | 3.12 |
| Ollama default speculation (different weights) | 4 | hermes | 2/2 | 2/2 | 3.00 |
| Ollama default speculation (different weights) | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| oMLX AR, native + norm overlay | 1 | hermes | 14/16 | 8/8 | 3.50 |
| oMLX AR, native + norm overlay | 1 | openclaw | 15/16 | 8/8 | 3.38 |
| oMLX AR, native + norm overlay | 4 | hermes | 2/2 | 2/2 | 2.50 |
| oMLX AR, native + norm overlay | 4 | openclaw | 2/2 | 2/2 | 2.50 |
| oMLX MTP, native + norm overlay | 1 | hermes | 14/16 | 8/8 | 3.50 |
| oMLX MTP, native + norm overlay | 1 | openclaw | 15/16 | 8/8 | 3.38 |
| oMLX MTP, native + norm overlay | 4 | hermes | 2/2 | 2/2 | 2.50 |
| oMLX MTP, native + norm overlay | 4 | openclaw | 2/2 | 1/2 | 1.00 |

Judge `claude-sonnet-5-5` completed 71/71 unique judgments, cost estimate $0.2433; 2 candidate answers were withheld by the privacy screen. Identical synthetic task/answer judgments are reused. Claude sees screened task/reference/answer only; engine identity and private agent envelopes are excluded. Its rubric inspects generated code without executing it.

The small suite supports these observed checks and scores. C4 repeats eight matched quality requests per configuration in fresh engines, with identical prompt bytes to C1. Exact answer agreement is separate from correctness. Numeric agreement tables are in `quality.json`.

## Speculative decoding during measured workloads

These tables cover the fixed 16-request cold and warm workloads. The snapshot retains each trial’s counters, availability and collection scope for the other measured workloads. A dash marks an unavailable count.

### oMLX INFO log excerpts

| Phase | Configuration | Clients | Excerpts/trials | Segments | Server IDs observed/requests | Head accepted/examined | Draft emits | Copy accepted/drafted | Batch activated/parked | Multirow verify traces |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cold | oMLX AR, native + norm overlay | 1 | 3/3 | 0 | 0/48 | — | — | — | 0/0 | 0 |
| Cold | oMLX AR, native + norm overlay | 2 | 3/3 | 0 | 0/48 | — | — | — | 0/0 | 0 |
| Cold | oMLX AR, native + norm overlay | 4 | 3/3 | 0 | 0/48 | — | — | — | 0/0 | 0 |
| Cold | oMLX MTP, native + norm overlay | 1 | 3/3 | 50 | 48/48 | 10656/16308 | 10656 | — | 0/0 | 0 |
| Cold | oMLX MTP, native + norm overlay | 2 | 3/3 | 64 | 48/48 | 9219/14132 | 9219 | 0/7 | 9/7 | 0 |
| Cold | oMLX MTP, native + norm overlay | 4 | 3/3 | 71 | 48/48 | 7474/11567 | 7492 | 18/28 | 15/9 | 0 |
| Warm chat | oMLX AR, native + norm overlay | 1 | 1/1 | 0 | 0/16 | — | — | — | 0/0 | 0 |
| Warm chat | oMLX AR, native + norm overlay | 2 | 1/1 | 0 | 0/16 | — | — | — | 0/0 | 0 |
| Warm chat | oMLX AR, native + norm overlay | 4 | 1/1 | 0 | 0/16 | — | — | — | 0/0 | 0 |
| Warm chat | oMLX MTP, native + norm overlay | 1 | 1/1 | 16 | 16/16 | 3630/5618 | 3632 | 2/7 | 0/0 | 0 |
| Warm chat | oMLX MTP, native + norm overlay | 2 | 1/1 | 25 | 16/16 | 317/508 | 317 | — | 5/5 | 0 |
| Warm chat | oMLX MTP, native + norm overlay | 4 | 1/1 | 10 | 9/16 | 97/141 | 97 | — | 2/1 | 0 |

Logger timing can leave gaps at trial boundaries. An excerpt can contain several segments for one server request ID. The table counts IDs within each excerpt without linking them to individual client requests. Learned-head acceptance uses examined positions as its denominator. Draft emits can include context copy, whose counters appear separately when logged. oMLX AR has MTP disabled. Activation and parking count log messages. The separate DEBUG diagnostic provides per-cycle evidence of multirow head acceptance. INFO can omit these traces, so their absence leaves batch execution unresolved.

### MTPLX latest metrics at trial end

| Phase | Configuration | Clients | Latest counters available/trials | Median head accepted | Median head drafted | Median rejections | Median verify calls | Observed depths |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cold | MTPLX AR (serial) | 1 | 3/3 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Cold | MTPLX AR (serial) | 2 | 3/3 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Cold | MTPLX AR (serial) | 4 | 3/3 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Cold | MTPLX MTP depth 3 (serial) | 1 | 3/3 | 270.0 | 723.0 | 200.0 | 241.0 | 3 |
| Cold | MTPLX MTP depth 3 (serial) | 2 | 3/3 | 291.0 | 661.0 | 176.0 | 221.0 | 3 |
| Cold | MTPLX MTP depth 3 (serial) | 4 | 3/3 | 265.0 | 738.0 | 211.0 | 247.0 | 3 |
| Warm chat | MTPLX AR (serial) | 1 | 1/1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Warm chat | MTPLX AR (serial) | 2 | 1/1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Warm chat | MTPLX AR (serial) | 4 | 1/1 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| Warm chat | MTPLX MTP depth 3 (serial) | 1 | 1/1 | 287.0 | 668.0 | 172.0 | 224.0 | 3 |
| Warm chat | MTPLX MTP depth 3 (serial) | 2 | 1/1 | 287.0 | 668.0 | 172.0 | 224.0 | 3 |
| Warm chat | MTPLX MTP depth 3 (serial) | 4 | 1/1 | 287.0 | 668.0 | 172.0 | 224.0 | 3 |

Each metrics snapshot describes the last completed request visible at trial end. Medians summarize those per-trial samples. Requests outside the latest snapshot are outside this sample. Per-depth and context-copy counters are available in the snapshot when the server reported them.

### Ollama default speculative decoder

| Phase | Clients | Excerpts with summaries/trials | Logged summaries/requests | Native accepted/drafted |
|---|---:|---:|---:|---:|
| Cold | 1 | 3/3 | 48/48 | 10091/14874 |
| Cold | 2 | 3/3 | 48/48 | 10141/15159 |
| Cold | 4 | 3/3 | 48/48 | 10140/15006 |
| Warm chat | 1 | 1/1 | 16/16 | 3444/5177 |
| Warm chat | 2 | 1/1 | 16/16 | 3324/4879 |
| Warm chat | 4 | 1/1 | 16/16 | 3338/4990 |

Counts use Ollama’s native request-summary definitions and installed NVFP4/MXFP8 weights. The other engines use separate counters and denominators.

## MTP norm-convention diagnostic

A separate copied runtime/config view corrects exactly two MTP input norms to match the producer/MTPLX BF16 convention. The six packed-quantization overrides are retained and tensor files remain unchanged. The short diagnostic used DEBUG logging; its timings do not establish the final speed ranking.

| Mode | Clients | Strict checks | Accepted head tokens | Draft emits (head or context copy) | Explicit multirow head acceptance |
|---|---:|---:|---:|---:|---|
| ar | 1 | 6/6 | 0 | 0 | False |
| ar | 2 | 6/6 | 0 | 0 | False |
| ar | 4 | 6/6 | 0 | 0 | False |
| mtp | 1 | 6/6 | 319 | 319 | False |
| mtp | 2 | 6/6 | 278 | 278 | True |
| mtp | 4 | 6/6 | 268 | 268 | True |

Acceptance counts are model-head counters. Emit totals can include context-copy drafts; the explicit multirow cost logger records head verification. Examined-position denominators are retained in JSON and are not treated as every deeper proposed token.

## Actual-agent tool round trip

Status: **failed**. Two real CLI frameworks use isolated synthetic workspaces and only their file-reading tool against the restored production MTPLX service. This is a restricted integration check, not a full-toolset/GUI test or a speed ranking.

| Framework | Tool round trip passed | Exact final fixture value | LLM requests | Requests carrying tool results |
|---|---|---|---:|---:|
| hermes | False | True | 3 | 1 |
| openclaw | False | False | 0 | 0 |

Protected configuration hashes unchanged: True. First model-request dispatch gap: — seconds. Fixture values and raw messages remain private.

## Scope and reproducibility

Checkpoint: `Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed` at `34ae535f2c817737a9c73c364fd6f20629f9a8f7`. `provenance.json` records runtime versions, source/config/kernel hashes and verified restoration. This post-template isolation study is separate from the historical optional-native-kernel comparison; changed prompt bytes are not pooled across those studies.

Sampled host telemetry includes compression, wired memory, allocated swap and swap movement counters where available. Allocated swap alone does not demonstrate active paging. Raw logs, full telemetry and private prompt captures stay outside Git. The public snapshots and `notebooks/Results.ipynb` contain numeric evidence only and make no network or model calls.
