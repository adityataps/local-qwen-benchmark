# Qwen4 serving experiment (Dec 2026)

> **Archived on 2026-12-11.** This is the first Qwen4 study (Dec 4–6), kept as it ran. Its successor, the v2 serving benchmark, is in [`../qwen4/`](../qwen4/README.md). Production still runs this study's winner.
>
> Three things moved on with v2 and are in `../qwen4/`, not here: [`ops/`](../qwen4/ops/) (`ops.sh`, `cutover.sh`) and the capture scripts that built the envelopes and jobs ([`capture_openclaw.py`, `capture_hermes.py`, `make_jobs.py`](../qwen4/capture/)). `private/`, `runs/` and `logs/` also stay in `../qwen4/` on the Mac Studio.
>
> The scripts here aren't meant to run from this folder: each one looks for `private/`, `runs/`, `capture/` and `ops/` in its own parent folder, which is now this archive. To rerun the study, check out `main` at `3e19773`, where it is still in `qwen4/`. Paths in the rest of this README are as they were.

Which Qwen4-35B-A3B serving configuration is best for the home lab's two agents, **OpenClaw** and **Hermes**, on the Mac Studio (M4 Max, 128 GB)? It tests the provider-side optimizations, **MTP speculative decoding** and **continuous batching**, against an out-of-the-box Ollama baseline. It then compares the two agents on the same real tasks.

This is a follow-up to the November Qwen3.8 study, archived unchanged in [`../qwen3.8-archive/`](../qwen3.8-archive/README.md). This folder is self-contained.

| Runtime | Weights | Role |
|---|---|---|
| Ollama 0.40.21 | `qwen4:35b-a3b` (nvfp4, MLX backend) | **Baseline** |
| oMLX 0.8.5 | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @ `1818a053e7` | MTP off vs MTP on |
| MTPLX | a Qwen4 pack, once one is published (none yet for 35B-A3B) | later |

## Results in brief

Production was switched to the winner on 2026-12-05: **oMLX 0.8.5 + Qwen4-35B-A3B-oQ4e-mtp with MTP on** (`ops/cutover.sh`).

| Warm, thinking on (Phase 4 means) | Ollama | oMLX MTP off | oMLX MTP on |
|---|---|---|---|
| One request, generation (OpenClaw / Hermes jobs) | 94 / 96 tok/s | 108 / 104 | **123 / 120** |
| One request, TPOT (OpenClaw / Hermes jobs) | 10.7 / 10.5 ms | 9.4 / 9.7 ms | **8.1 / 8.4 ms** |
| 4 concurrent, total (OpenClaw / Hermes jobs) | 127 / 132 tok/s | **168 / 164** | 161 / 156 |

- **MTP on** generates 13–15% faster than MTP off for a single request, and is 4–6% behind when 2–4 requests overlap. About 90% of real busy time is a single request.
- **Ollama** is slowest, noisy under concurrency, but quickest to the first token.
- **Quality:** the gate passes. MTP is near-lossless but not bit-exact.
- **Agents on real tasks (Phase 5)**, same model and server, 8 scored tasks × 3 repetitions:
  - Hermes passed 48/48, OpenClaw 47/48.
  - Through its gateway, OpenClaw is about 1.3× slower at the median (24.9 s vs 18.6 s per task), almost entirely on multi-step coding tasks, where it takes 2–3× as many steps.
  - Headless `openclaw agent exec` adds about 23 s of startup per run, which the gateway doesn't.

Full write-ups are in [`docs/`](docs/), copies of the Obsidian notes; start with [`Qwen4 - Experiment Plan.md`](docs/Qwen4%20-%20Experiment%20Plan.md). Exported metrics are in [`results/`](results/).

## Phases

| Phase | What | Results |
|---|---|---|
| 1 | Real traffic shape, read-only: prompt sizes, cache hits, reply and reasoning lengths, concurrency | `results/phase1/` |
| 2 | Workloads: each agent's real request envelope + public oMLX docs as history (OpenClaw ~25/40K-token sessions, Hermes ~46/54K with `read_file` tool history) | — |
| 3 | Screen: concurrency {1, 2, 4} × cache {cold, warm} × thinking {off, on} × 3 runtimes, replies capped at 512 tokens | `results/screen-20261204/`, `results/hermes-screen-20261205/` |
| 4 | Warm thinking-on cells at C1/C2/C4 × 3 runtimes × 3 repetitions, rotating order, identical prompts within a repetition | `results/final-20261205/`, `results/hermes-final-20261205/` |
| 5 | 8 scored real tasks (find, trace, count, debug, fix, add a feature, data, write-up) through Hermes and OpenClaw on one server, 3 repetitions | `results/phase5/` |

## Layout

All commands run from this folder (`qwen4/`). Every script finds this folder itself, wherever it's called from.

| Folder | Phase | What's in it |
|---|---|---|
| [`capture/`](capture/) | 1–2 | `phase1_traffic.py`, `phase1_hermes.py`: traffic stats from OpenClaw's `openclaw-agent.sqlite` and Hermes's `state.db` (read-only, metadata only). `capture_openclaw.py`, `capture_hermes.py`: each agent's exact request envelope (system prompt + tools), without inference or config changes. `make_jobs.py`: build the jobs (`--harness openclaw\|hermes`), sized with the Qwen4 tokenizer |
| [`harness/`](harness/) | 3–5 | `bench.py`: run **one cell** (prime sessions when warm or add a nonce when cold, keep C requests in flight, stream and timestamp tokens, sample memory, parse oMLX MTP stats). `run_cells.py`: a set of cells in a shuffled order with start and end anchors. `start_omlx.sh`: oMLX 0.8.5 test server on `:8003`, MTP on or off, fresh cache per label. `prefill_interference.py`: a cold prompt arriving while a reply streams. `status.py`: live progress |
| [`windows/`](windows/) | 3–4 | One downtime window each: `run_screen.sh` (Phase 3), `run_final.sh` (Phase 4), `batching_bench.sh` (the 2026-12-06 prod batching check) |
| [`ops/`](ops/) | all | `ops.sh`: take production down for a window and bring it back (suspends OpenClaw with a lease renewed every 45 s, stops Hermes and prod oMLX, arms a watchdog). `cutover.sh`: `apply` / `rollback` of the production switch to oMLX 0.8.5 + Qwen4 MTP on, with backups |
| [`analysis/`](analysis/) | 3–5 | `screen_summary.py`, `final_summary.py`, `quality.py` (errors, tool calls, empty answers, loops, MTP on vs off agreement), `export_results.py` (rebuild `results/` from `runs/`, metrics only), `Qwen4Experiment.ipynb` (evidence trail) |
| [`phase5/`](phase5/) | 5 | `make_fixtures.py` (fixtures and answer key), `tasks.json`, `check.py` (automatic scoring), `run_phase5.py` (Hermes, headless OpenClaw, or an OpenClaw test gateway), `hermes_profile.py`, `openclaw_gw_profile.py`, `run_window.sh`, `summarize.py` |
| [`docs/`](docs/) | all | The write-ups (copies of the Obsidian notes) |
| [`results/`](results/) | all | Exported metrics, safe for Git |

Gitignored, on the Mac Studio only: `private/` (captured envelopes and jobs), `runs/` (raw runs and server caches) and `logs/`.

## Running

```sh
# Phase 1 (read-only)
python3 -I capture/phase1_traffic.py --class interactive
python3 -I capture/phase1_hermes.py

# Phase 2: capture envelopes, build jobs (the oMLX 0.8.5 venv has the Qwen4 tokenizer)
python3 -I capture/capture_openclaw.py default
python3 -I capture/capture_hermes.py --platform discord
~/.local/share/llm-serving-trial/omlx-085/venv/bin/python -I capture/make_jobs.py [--harness hermes]

# Phases 3-4, in a downtime window
ops/ops.sh down && windows/run_screen.sh <run-id> [jobs-file] && windows/run_final.sh <run-id> [jobs-file]; ops/ops.sh up
python3 -I analysis/final_summary.py runs/<run-id>; python3 -I analysis/quality.py runs/<run-id>

# Phase 5
python3 -I phase5/make_fixtures.py
ops/ops.sh down && phase5/run_window.sh <run-id> 3; ops/ops.sh up
python3 -I phase5/summarize.py <run-id>

# Export metrics for Git
python3 -I analysis/export_results.py
```

## Privacy

`private/` (the agents' real system prompts and tools, the jobs, per-request Phase 1 metadata) and `runs/` (raw replies, transcripts and server caches, about 370 GB) are **gitignored** and never committed. `results/` holds only metrics: `analysis/export_results.py` strips `content_text` and `reasoning_text` from every request record, and Phase 5 keeps scores, timings and token and tool counts, not transcripts. `phase5/fixtures/` (a copy of the oMLX source plus the answer key) is rebuilt by `phase5/make_fixtures.py`.

On the Mac Studio, `~/.local/share/llm-serving-trial/qwen4-exp` is a symlink to this folder.
