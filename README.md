# Local Qwen benchmark

Benchmarks of local Qwen serving on a 128 GiB M4 Max Mac Studio, for the home lab's two agents, OpenClaw and Hermes.

| Folder | What | Status |
|---|---|---|
| [`qwen4/`](qwen4/README.md) | **Qwen4 serving benchmark v2 (Dec 2026).** oMLX, MTPLX and Ollama compared for serving Qwen4-35B-A3B to both agents, each in its fastest form (MTP or DFlash2 speculation, batching) and with speculation off: prefill, decode and parallel throughput, with power and temperature. | In progress |
| [`qwen4-v1-archive/`](qwen4-v1-archive/README.md) | **First Qwen4 study (Dec 4–6, 2026).** Qwen4-35B-A3B on an Ollama baseline vs oMLX 0.8.5 with MTP speculative decoding on and off, with continuous batching, then real agent tasks through both agents. Production runs the winner: oMLX with MTP on. | Archived |
| [`qwen3.8-archive/`](qwen3.8-archive/README.md) | **Qwen3.8 study (Nov 2026).** oMLX, MTPLX and Ollama compared on Qwen3.8 Flash-Next: native kernels, MTP metadata repair, cold and warm replay, answer evaluation. | Archived |

Each folder is self-contained, with its own README, code, results and notes. Raw runs, captured agent prompts and replies stay out of Git (see `.gitignore`).

The Python environment is managed with [uv](https://docs.astral.sh/uv/) (`pyproject.toml`, `uv.lock`, Python 3.13). Set it up once from the repo root:

```bash
uv sync
```

Python is linted and formatted with [Ruff](https://docs.astral.sh/ruff/) (config in `ruff.toml`; the archived Qwen3.8 study is excluded):

```bash
uv run ruff check .
uv run ruff format .
```
