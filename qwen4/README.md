# Qwen4 serving experiment (Dec 2026)

Which Qwen4-35B-A3B serving configuration is best for **OpenClaw** on the Mac Studio (M4 Max, 128 GB)? It tests the provider-side optimizations, **MTP speculative decoding** and **continuous batching**, against an out-of-the-box Ollama baseline.

This is a follow-up to the November Qwen3.8 study in the rest of this repository. That code and those results are unchanged. This folder is self-contained.

| Runtime | Weights | Role |
|---|---|---|
| Ollama 0.40.21 | `qwen4:35b-a3b` (nvfp4, MLX backend) | **Baseline** |
| oMLX 0.8.5 | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @ `1818a053e7` | MTP off vs MTP on |
| MTPLX | a Qwen4 pack, once one is published | later |

**Screening grid** (per runtime config): concurrency {1, 2, 4} × cache {cold, warm} × thinking {off, on} = 12 cells, one repetition. Finalists then get three repetitions. Replies are capped at 512 tokens. The Obsidian notes (`Personal/Projects/HomeLab/Qwen4/`) hold the plan, decisions and results write-up. [`Qwen4Experiment.ipynb`](Qwen4Experiment.ipynb) is the evidence trail.

## Files

| File | Phase | What it does |
|---|---|---|
| `phase1_traffic.py` | 1 | Prompt sizes, cache hits, reply and reasoning lengths, and concurrency of real OpenClaw requests, from each agent's `openclaw-agent.sqlite` (read-only, metadata only). `--class interactive\|cron` |
| `capture_openclaw.py` | 2 | Records OpenClaw's exact request: one `openclaw agent exec` turn with a per-run config override pointing the real provider at a fake local server. No inference, no saved config change |
| `make_jobs.py` | 2 | 12 jobs = 4 sessions (about 25K and 40K tokens) × 3 long-answer questions. The captured envelope plus public oMLX docs stand in for conversation history. Sized with the Qwen4 tokenizer |
| `bench.py` | 2–4 | Runs **one cell**: primes sessions (warm) or adds a random tag at the start (cold), keeps C requests in flight, streams and timestamps tokens, samples memory each second, parses oMLX MTP stats from the server log |
| `Qwen4Experiment.ipynb` | all | Walks through each phase and analyzes every cell under `runs/` against the Ollama baseline |

## Running

```sh
# Phase 1 (system python, read-only)
python3 -I phase1_traffic.py --class interactive
python3 -I phase1_traffic.py --csv private/phase1_requests.csv

# Phase 2: capture the envelope, then build jobs (needs the oMLX 0.8.5 venv for the Qwen4 tokenizer)
python3 -I capture_openclaw.py default
~/.local/share/llm-serving-trial/omlx-085/venv/bin/python -I make_jobs.py

# One cell (system python, stdlib only)
python3 -I bench.py --base-url http://127.0.0.1:8003/v1 --model Qwen4-35B-A3B-oQ4e-mtp \
    --label omlx-mtp-on --concurrency 1 --cache warm --thinking on \
    --out runs/<run-id> --server-log <omlx server log>
```

Labels used by the notebook: `ollama-baseline`, `omlx-mtp-off`, `omlx-mtp-on`. Cell directories are `runs/<run-id>/<label>__c<C>-<cache>-think<on|off>/`. `runs/dryrun/` is a harness check against prod Qwen3.8 and is excluded from comparisons.

## Privacy

`private/` (OpenClaw's real system prompt and tools, the jobs, per-request Phase 1 metadata) and `runs/` (raw replies) are **gitignored** and never committed. Publish only aggregated summaries, as the November study did.

On the Mac Studio, `~/.local/share/llm-serving-trial/qwen4-exp` is a symlink to this folder.
