# Local Qwen benchmark: Qwen3.8 study (archived)

> **Archived 2026-12-10.** This is the November 2026 Qwen3.8 study, moved here unchanged from the repository root. Run its commands from this folder (`cd qwen3.8-archive`); its code finds files relative to this folder. Current work is in [`../qwen4/`](../qwen4/README.md).

**Start here:** the [plain-language results guide](docs/guide/README.md) explains each trial, how to read the numbers, and what the results mean.

**Follow-up (Dec 2026):** the [Qwen4 serving experiment](../qwen4/README.md) compares an Ollama baseline with oMLX MTP on and off, and with batching, for OpenClaw. It's self-contained in `../qwen4/`.

Measurements of local Qwen serving on a 128 GiB M4 Max Mac Studio, using captured Hermes and OpenClaw prompt envelopes. The harness measures first-token latency, decoding speed, request throughput, cache reuse and answer quality.

**Completed:** the [five-configuration matched comparison](results/2026-11-24-final-comparison/README.md), cold/cache-enabled replay, answer evaluation, and a productive MTP norm-convention diagnostic. Historical studies and the restricted actual-agent integration outcome remain separately labelled.

## Findings

- [oMLX native kernels: results and limits](results/2026-11-23-omlx-native-kernels/README.md). Three repetitions at concurrency 1/2/4, mixed Hermes/OpenClaw backlogs, matched pairs, warm-cache replay and quality evaluation.
- [MTP metadata repair: validation](results/2026-11-23-omlx-mtp-repair/README.md). The same weights load with six quantization overrides. All 36 strict checks passed, but the workload logs reported zero accepted drafts; useful acceleration is unproven.
- [Incomplete four-engine run](results/2026-11-22-incomplete-four-engine/README.md). Diagnostic partial results, stopped by the Ollama cache-validation guard. No final three-engine ranking.

With native kernels, matched Hermes TTFT fell from 31.06 to 21.07 seconds and OpenClaw TTFT from 37.72 to 25.70 seconds. Single-stream decoding remained about 48 tok/s. Warm-prefix native oMLX throughput rose from 44.47 tok/s at concurrency 1 to 93.02 tok/s at concurrency 4. These observations describe the recorded workloads and installed configurations.

![Cold-prefix backlog measurements](results/2026-11-23-omlx-native-kernels/throughput.png)

## Notebooks and method

- [Published-results notebook](notebooks/Results.ipynb) reads only the committed numeric snapshots. It makes no network or model calls.
- [Benchmark notebook](Benchmark.ipynb) controls private prompt replay, timing, Claude grading and analysis on the Mac Studio.
- [Actual-agent integration notebook](notebooks/AgentIntegration.ipynb) checks a restricted file-tool round trip after the timing pipeline; its default mode only reads existing results.
- [Method, controls and recovery](docs/methodology.md) describes cache/token audits, counterbalancing, metrics, service isolation and cost controls.
- [MTP repair design](docs/superpowers/specs/2026-11-23-mtp-metadata-repair-design.md) records the approved weight-preserving approach.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-client.lock
.venv/bin/python -m unittest discover -s tests
```

Open `notebooks/Results.ipynb` in a Jupyter-capable editor or frontend and select the `.venv` kernel. The lock file supplies the kernel/client and analysis packages; a browser notebook frontend is optional and installed separately. Timing requires the Mac Studio, the existing pinned engine/model installations, and local prompt captures; it temporarily isolates agent services and restores them using durable receipts. Claude grading is a separate explicitly selected stage.

## Repository layout

```text
Benchmark.ipynb          Private replay and experiment controller
notebooks/Results.ipynb  Analysis of committed numeric results
qwen_bench/              Streaming client, metrics, lifecycle and repair tools
scripts/                Capture, notebook execution and artifact mirroring
tests/                  Regression tests
results/                Shareable reports, numeric snapshots and provenance
docs/                   Method, scope and implementation records
local/                  Ignored local archive of original checkouts and raw data
```

The canonical local checkout is `~/Local/Dev/Repos/local-qwen-benchmark`. The completed Mac Studio jobs remain at their recorded `~/Dev/Experiments/` paths. Model weights and installed runtimes remain outside Git.

## Data and reproducibility

The completed kernel study’s measurement snapshot contains 98 validated conditions and 606 request metric rows. It explicitly excludes captured system/tool text, candidate answer text, raw stream events, credentials and absolute machine paths. Judge summaries contain scores/cost/coverage; the six metadata overrides and model/source hashes are included separately. See each result directory's provenance and JSON files.

Private replay records, executed notebooks, logs and environments are retained locally under `local/legacy/` and ignored by Git. Local `runs`, `private` and `.venv` links keep the harness usable; old experiment paths remain compatibility links. A fresh clone contains the shareable snapshots, not those local inputs. Exact reproduction of the historical private-envelope runs requires the retained captures; the synthetic workloads and templates are in the harness.

The oMLX kernel study used source commit `332552c`; repair validation used `f3e3200`. Both commits are preserved in this repository's history. The code on `main` also contains the later repair validation tools. The small accuracy suite and three timing repetitions do not establish universal quality or reliable p95 latency.


Latest follow-up: [three warm repetitions and successful actual-agent validation](results/2026-11-24-warm-replication/README.md). Original measurements and quality judgments are preserved.
