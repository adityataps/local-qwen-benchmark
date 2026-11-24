# Benchmark method and recovery

The experiment compares installed Ollama default speculation, oMLX AR, MTPLX AR and serial MTPLX MTP on the Mac Studio. `Benchmark.ipynb` is the entry point. Timing runs on the Mac Studio over loopback. Analysis can run elsewhere from the saved results.

The legacy internal ID `ollama-ar` identifies the installed Ollama configuration; it **does not mean speculation is disabled**. Calibration logs contain speculative decoding statistics with drafted/accepted tokens and adaptive depth. Human-facing reports label it accordingly. The controlled AR/MTP ablation is within MTPLX. Ollama also uses different weights, so it remains a practical deployment comparison.

## Run

The canonical local checkout is `~/Local/Dev/Repos/local-qwen-benchmark`. The completed Mac Studio jobs used `~/Dev/Experiments/qwen-serving-benchmark`; frozen records retain that location. It has an isolated `.venv` and `qwen-benchmark` Jupyter kernel. Existing engine installations and checkpoints are reused without upgrades.

The optional Xcode/native-kernel experiment uses the explicit configuration `omlx-ar-native`. Its cloned environment is `~/.local/share/llm-serving-trial/omlx-native/venv`; the original `omlx-ar` environment remains unchanged. The same pinned source and existing dependency versions are retained. Each new run records the actual environment path, native-kernel load status and compiled-library SHA-256 hashes in its manifest. A successful build establishes availability; selected model paths may still use generic or JIT kernels.

Set `BENCH_ENGINES=omlx-ar,omlx-ar-native` for the paired pilot and full main/warm comparison; `BENCH_ENGINES=omlx-ar-native` also supports a native-only rerun. The paired full comparison repeats the baseline under the current machine conditions, with the existing engine-order and concurrency rotation. Explicit `BENCH_OMLX_VENV` and `BENCH_OMLX_NATIVE_VENV` overrides require complete environments and are recorded in provenance. Use fresh run IDs: this extension changes frozen harness hashes and must not resume the earlier incomplete four-engine run. Finish installations and record idle/thermal conditions before timing.

The frozen Hermes profile is a fresh **CLI** inspection-agent envelope. The OpenClaw profile is a fresh isolated **agent exec** envelope with its configured workspace context. These are prompt replays; gateway history, platform-specific tools and full agent task execution are separate variables. The local analysis environment uses kernel `qwen-benchmark-local-analysis` and can inspect saved Studio results without starting inference.

```bash
cd ~/Dev/Experiments/qwen-serving-benchmark
BENCH_STAGE=pilot BENCH_RUN_ID=my-pilot .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=main BENCH_RUN_ID=my-main .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=warm BENCH_RUN_ID=my-warm .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=analysis BENCH_RUN_ID=my-main .venv/bin/python scripts/run_notebook.py
BENCH_STAGE=judge BENCH_RUN_ID=my-main .venv/bin/python scripts/run_notebook.py
```

Each execution writes `Benchmark-<stage>-executed.ipynb`. The default stage is analysis, so opening or running the notebook with default settings does not stop services or spend credits. Raw streams, launch settings, telemetry, prompt hashes and condition checkpoints live in `runs/<run-id>/`. A condition with `trial.json` is reused on resumption; incomplete evidence is renamed and retained. A new process directory is used on each engine start.

Performance: 16 fixed synthetic jobs, half under each frozen agent envelope, at client concurrency 1/2/4, three counterbalanced repetitions. Five matched plain/Hermes/OpenClaw singleton and plain/plain, Hermes/Hermes, OpenClaw/OpenClaw, Hermes/OpenClaw pair baselines supplement the backlog test.

The primary tests use the shared HF template to render the complete messages and tools once. oMLX/MTPLX receive raw `/v1/completions`; Ollama receives `/api/generate` with `raw=true`, thinking off and `num_ctx=65536`. Expected/reported token counts must match. Long-prefix reuse is disabled/bypassed and additionally prevented by an early identifier, fixed across engines for each condition. MLX requires zero reuse; the separately labelled Ollama comparison allows up to four shared header tokens. Larger or unverified reuse stops the run. Identifiers vary across repetition/concurrency; actual lengths and prompt/token hashes are retained. The original chat pilot discovered omitted oMLX tool schemas and substantial Ollama cache reuse and is diagnostic evidence, not a primary performance result.

The final follow-up repairs a second isolation defect: the shared template emits tools before the system-message body, so the earlier message-level identifier came after a large common prefix. `isolate_jobs` now keeps the envelope intact and supplies a nonce; `render_jobs` inserts a token-aware two-word identifier immediately after the rendered Qwen system header, ahead of tools. An actual-tokenizer audit bounds common leading tokens across planned cold requests at four (three system-header tokens and at most one nonce-word token). The legacy `header_only` cache category denotes that bounded initial reuse; it does not imply schemas were cached. Per-request server counters still enforce the bound. This changes prompt bytes, requires fresh run IDs and a fresh native-oMLX control, and must not be pooled with the earlier native-kernel study as identical prompts.

Use `BENCH_STAGE=cache-pilot BENCH_ENGINES=ollama-ar` for the full 16-job concurrency-4 cold-cache gate. The optional `mtp-norm-diagnostic` notebook stage uses the explicitly prepared [MTP norm overlay](mtp-norm-overlay.md), requires accepted/emitted drafts at C1, and records C2/C4 batch-cycle evidence. `omlx-mtp-native` selects that MTP configuration; its AR control uses the same verified runtime/view. Set `BENCH_OMLX_NATIVE_VENV`, `BENCH_OMLX_NATIVE_MODEL_DIR` and `BENCH_MTP_NORM_OVERLAY_MANIFEST` together. DEBUG logging is for the bounded diagnostic only; primary timing uses normal INFO logging.

Quality: all 24 reference-backed tasks under **both** envelopes at concurrency 1; an 8-request subset also at concurrency 4. Integer/JSON tasks are checked locally. Claude sees only the synthetic task, reference and redacted answer. Duplicate task+answer judgments are reused, and engine identity is hidden. The notebook uses an initial $4 budget ceiling, reserves the maximum output cost before each paid call, and stops on an ambiguous failure instead of silently retrying it. `ANTHROPIC_API_KEY` is read from the Mac Studio's `~/.env` as data, never sourced as shell commands.

The `warm` stage is a separate, single-repetition secondary chat comparison. It enables prefix reuse, primes both agent prefixes and runs the workload at concurrency 1/2/4. Ollama uses native `/api/chat` so context and thinking controls remain explicit. Chat rendering may differ and is labelled as a deployment comparison. Counters must show actual reuse before calling it warm. Quality responses are generated after all primary speed trials; the concurrency-4 subset uses the exact same prompts as concurrency 1 in fresh engines. Claude grading runs after all timing.

`python -m qwen_bench.pipeline --main-id <id> --warm-id <id>` executes main, warm, capped Claude grading, analysis and a standalone `REPORT.md`, writing `pipeline-status.json` and stage logs. It stops on a failed stage. Existing condition checkpoints require a validated completion marker and unchanged frozen inputs. Per-process warmup/priming is always repeated. The initial judge gold-fixture smoke test is separate from model accuracy results.

`STATUS.md` is refreshed by a temporary MacBook mirror process every minute. The mirror copies completed artifacts and exits after the pipeline completes or fails. The active run IDs are in `pipeline-status.json`; diagnostic/aborted runs stay separate. Hermes services are discovered in both GUI and user launchd domains and restored to their original domain.

On successful completion, the local mirror appends the numeric report to `Personal/Blog/Two Agents, One Qwen - Batching vs MTP on a Mac Studio/Qwen benchmark - Experiment results.md` in the Obsidian vault. Each blog post has its own folder; the draft links to supporting research, results and remaining-test notes. The exporter preserves the results note's metadata and existing text, saves a private backup, and avoids duplicate sections for the same run. The Studio job continues independently if the MacBook sleeps; local mirroring catches up when it resumes.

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

Private prompt captures and raw replay requests are git-ignored. Review/redact artifacts before using them in a public blog post. The canonical repository is private at https://github.com/adityataps/local-qwen-benchmark; the blog remains an unpublished Obsidian draft.

Run regression tests with `python3 -m unittest discover -s tests -v`.
