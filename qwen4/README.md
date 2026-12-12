# Qwen4 serving benchmark, v2 (Dec 2026)

Which runtime should serve Qwen4-35B-A3B to the home lab's two agents, **OpenClaw** and **Hermes**, on the Mac Studio (M4 Max, 128 GB)? This benchmark compares **oMLX**, **MTPLX** and **Ollama**, each in its fastest form (MTP or DFlash2 speculative decoding, batching) and with speculation off as a reference. It measures prefill speed, decode speed and throughput with 1, 2 and 4 requests at once, plus power, temperature, memory and speculation acceptance.

**Status: in progress.** The design is agreed; the library is being built and reviewed piece by piece. Nothing has run yet. The first Qwen4 study (Dec 4–6), whose winner production runs today, is archived in [`../qwen4-v1-archive/`](../qwen4-v1-archive/README.md).

Start with the design: [`docs/Qwen4 - Benchmark v2 Design.md`](docs/Qwen4%20-%20Benchmark%20v2%20Design.md). It covers the configs compared, the three tests, the fixed settings, the run structure, and every decision with its reason.

## Configs

| # | Config | Runtime |
|---|---|---|
| 1–3 | `omlx-off`, `omlx-lmtp`, `omlx-dflash` | oMLX 0.8.6rc1: speculation off, Lightning MTP, DFlash2 |
| 4–6 | `mtplx-off`, `mtplx-mtp`, `mtplx-dflash` | MTPLX 3.0.0: speculation off (`ar_batch`), MTP, DFlash2 |
| 7 | `ollama-mtp` | Ollama 0.40.22 with its built-in MTP drafting, 4 parallel slots |
| S | `omlx085-lmtp` | oMLX 0.8.5 Lightning MTP: a spot check against the version production runs |

Ollama with speculation off is left out: it can't be turned off cleanly in 0.40.22. The design doc explains this and the other configs left out. Section 2.1 of the design doc explains how oMLX's speculation (Lightning MTP and DFlash) behaves when requests are batched, which matters for reading its results at 2 and 4 requests at once.

## Layout

All commands run from this folder (`qwen4/`).

| Path | What's in it |
|---|---|
| [`bench/`](bench/) | The library. Each module's docstring explains it; start with [`bench/__init__.py`](bench/__init__.py), which gives the reading order and a glossary |
| [`bench/tests/`](bench/tests/) | Unit tests, against fake servers and made-up inputs |
| [`capture/`](capture/) | `capture_openclaw.py`, `capture_hermes.py`: each agent's exact request envelope (system prompt and tools). `make_jobs.py`: the agent-shaped jobs, sized with the Qwen4 tokenizer. Carried over from v1; v2 uses their outputs unchanged |
| [`ops/`](ops/) | `ops.sh`: take production down for a test window and bring it back. `cutover.sh`: apply or roll back a production runtime switch |
| [`docs/`](docs/) | The v2 design doc |

Still to come: server control, the unit runner and queue, the notebooks, and a status and results dashboard (Flask and React) on the local network.

## Running

```sh
# Once, from anywhere in the repo: the Python 3.13 environment
uv sync

# Unit tests
uv run python -m unittest discover -s bench/tests

# Build the prefill and decode prompts once (needs the omlx-085 environment, which has the Qwen4 tokenizer)
~/.local/share/llm-serving-trial/omlx-085/venv/bin/python -I bench/build_inputs.py
```

Lint and format with Ruff from the repository root: `uv run ruff check .` and `uv run ruff format .`.

## Privacy

`private/` (the agents' real system prompts and tools, the jobs and prompts) and `runs/` (raw replies and server caches) are gitignored and never committed. Only summary numbers are committed.

On the Mac Studio, `~/.local/share/llm-serving-trial/qwen4-exp` is a symlink to this folder.
