# Qwen serving benchmark

The experiment compares Ollama AR, oMLX AR, MTPLX AR and serial MTPLX MTP on the Mac Studio. `Benchmark.ipynb` is the entry point. Timing runs on the Mac Studio over loopback. Analysis can run elsewhere from the saved results.

## Run

The Mac Studio checkout is `~/Dev/Experiments/qwen-serving-benchmark`. It has an isolated `.venv` and `qwen-benchmark` Jupyter kernel. Existing engine installations and checkpoints are reused without upgrades.

```bash
cd ~/Dev/Experiments/qwen-serving-benchmark
BENCH_STAGE=pilot BENCH_RUN_ID=my-pilot .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=main BENCH_RUN_ID=my-main .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=warm BENCH_RUN_ID=my-warm .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=analysis BENCH_RUN_ID=my-main .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=judge BENCH_RUN_ID=my-main .venv/bin/python scripts/run_notebook.py
```

Each execution writes `Benchmark-<stage>-executed.ipynb`. The default stage is analysis, so opening or running the notebook with default settings does not stop services or spend credits. Raw streams, launch settings, telemetry, prompt hashes and condition checkpoints live in `runs/<run-id>/`. A condition with `trial.json` is reused on resumption; incomplete evidence is renamed and retained. A new process directory is used on each engine start.

Performance: 16 fixed synthetic jobs, half under each frozen agent envelope, at client concurrency 1/2/4, three counterbalanced repetitions. Same request payloads across engines for each condition. Long-prefix reuse is disabled/bypassed and additionally prevented by an early request identifier; identifiers differ by repetition/concurrency and are fixed across engines. Input token counts are retained to expose the small identifier/prompt-length variation. Cache reports and raw logs must be audited before calling a condition cold.

Quality: all 24 reference-backed tasks under **both** envelopes at concurrency 1; an 8-request subset also at concurrency 4. Integer/JSON tasks are checked locally. Claude sees only the synthetic task, reference and redacted answer. Duplicate task+answer judgments are reused, and engine identity is hidden. The notebook uses an initial $4 budget ceiling, reserves the maximum output cost before each paid call, and stops on an ambiguous failure instead of silently retrying it. `ANTHROPIC_API_KEY` is read from the Mac Studio's `~/.env` as data, never sourced as shell commands.

The `warm` stage is a separate, single-repetition secondary comparison. It enables prefix reuse, primes both agent prefixes and runs the same workload at concurrency 1/2/4. Cache counters must show actual reuse before interpreting it as a warm result. Quality responses are generated after all primary speed trials; Claude grading is a later separate stage.

## Recovery

An experiment snapshots loaded launchd services and configuration hashes, freezes agent GUI trees, stops managed gateways/backends and restores them in `finally`. It restores the **current** MTPLX service, not the earlier Ollama setup. Receipt files are saved before side effects. The host lock prevents two benchmark runs from overlapping.

If a kernel or computer is forcibly killed, recover from that run's newest receipt before restarting:

```bash
.venv/bin/python -m qwen_bench.host restore runs/<run-id>/restore-<id>.json
```

Receipts include restoration errors and changed config hashes. `restored: true` means service bootstraps succeeded; inspect health before assuming the large model is ready. Never restore from another run's receipt while a benchmark is active.

## Interpretation

- oMLX/MTPLX use the optimized checkpoint revision recorded in the run manifest. oMLX uses a layout adapter whose tensor payloads were verified in the earlier trial. Their dependency versions differ and remain pinned in provenance.
- Ollama uses the installed mixed NVFP4/MXFP8 model package. Its result is a practical deployment comparison, not an identical-weights engine benchmark. Importing the shared group-32/64 affine pack without conversion is not established.
- Cold-prefix TTFT includes full agent prefill; warm-prefix serving requires a separately labelled experiment. Disabling the agent apps does not clear the server's prefix cache.
- `decode_tok_s` is an approximation from usage counts and first/last generated chunks. Chunks can contain multiple tokens. Provider timings and raw packets are retained; no token-level interarrival measurements are invented.
- Aggregate tok/s divides successful output tokens by full batch makespan, including terminal-event waits. `aggregate_content_tok_s` uses last content instead. Both rates become unavailable if usage counts are missing.
- Median and observed spread from three trial repetitions are descriptive; do not claim a reliable p95 or universal accuracy conclusion.
- Performance tasks intentionally use a 512-token cap and often finish by truncation. Quality tasks have separate output budgets, and truncation remains visible.
- Existing swap allocation is recorded. New swap-outs, compression, thermal state and process RSS are recorded per trial; an allocated swap file alone does not establish active benchmark swapping.

Private prompt captures and raw replay requests are git-ignored. Review/redact artifacts before using them in a public blog post. No remote repository or publication is configured.

Run regression tests with `python3 -m unittest discover -s tests -v`.
