# Qwen4 serving benchmark v2: design (draft for review)

Status: **agreed 2026-12-11** (sections 1–9). Code is reviewed in pieces before the smoke run.
Replaces the scrapped Dec 11 full rerun (`windows/full_rerun.sh` on branch `feat/qwen4-full-rerun`), whose data is not used.

## 1. The question

Which runtime configuration should serve Qwen4-35B-A3B to the home lab's agents (Hermes and OpenClaw)
on the Mac Studio (M4 Max, 128 GB): **oMLX**, **MTPLX** or **Ollama**, each in its best-optimized form?

The answer comes from speed and parallel throughput, measured separately for prefill and decode, plus an
agent-shaped workload. Answer quality is out of scope: speculative decoding (MTP, DFlash2) is lossless in
distribution, so within a runtime it doesn't change answers. Across runtimes the 4-bit weight builds differ,
and we accept that as part of each runtime's package.

## 2. What is compared

| # | Config | Runtime | Speculation | Concurrency handling |
|---|---|---|---|---|
| 1 | `omlx-off` | oMLX 0.8.6rc1 | none | continuous batching |
| 2 | `omlx-lmtp` | oMLX 0.8.6rc1 | Lightning MTP | continuous batching, speculation in the batch |
| 3 | `omlx-dflash` | oMLX 0.8.6rc1 | DFlash2 | continuous batching, "concurrent rows" (rc1 docs) |
| 4 | ~~`mtplx-off`~~ (dropped, see below) | MTPLX 3.0.0 | none (`--speculation off --no-mtp`) | `--scheduler-mode ar_batch` |
| 5 | `mtplx-mtp` | MTPLX 3.0.0 | MTP head (`--speculation mtp`) | default scheduler (batches with speculation, probe 2026-12-11) |
| 6 | `mtplx-dflash` | MTPLX 3.0.0 | DFlash2 (`--speculation block-drafter`) | default scheduler |
| 7 | `ollama-mtp` | Ollama 0.40.22 | MTP head (always on) | `OLLAMA_NUM_PARALLEL=4` |
| S | `omlx085-lmtp` | oMLX 0.8.5 | Lightning MTP | spot check of rc1 vs production's 0.8.5 |
| 8 | `ollama-dflash` | Ollama 0.40.22 | DFlash2, inside the model (`qwen4:35b-a3b-dflash2-nvfp4`) | `OLLAMA_NUM_PARALLEL=4` |
| 9 | `omlx086rc2-lmtp` | oMLX 0.8.6rc2 | Lightning MTP | as 2 |
| 10 | `omlx086rc2-dflash` | oMLX 0.8.6rc2 | DFlash2 | as 3 |
| 11 | `mtplx301-mtp` | MTPLX 3.0.1 | MTP head | as 5 |
| 12 | `mtplx301-dflash` | MTPLX 3.0.1 | DFlash2 | as 6 |

Configs 8–12 were added on 2026-12-13, after the first full run (section 2.2).

Weights:
- oMLX: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @ `1818a053e7`.
- MTPLX: `Qwen4-35B-A3B-MTPLX-Optimized-Speed`.
- Ollama: `qwen4:35b-a3b`.

Both DFlash2 configs use the identical drafter file (`RadixArk/Qwen4-35B-A3B-Dflash2`,
`model.safetensors` sha256 `50dd263e…`), the copy already on disk in MTPLX's pack.

**Left out, and why:**
- **`mtplx-off`, dropped after the smoke run (2026-12-12).**
  - **What happened:** its `hermes-c4-high` cell reached 100 GB server memory and 91% memory pressure, and swap grew by about 5 GB.
  - **Why that rules it out:** sustained swapping would skew its own numbers and every unit after it. The two MTPLX speculation configs peaked at about 68 GB and 52% pressure.
  - **The baseline that stays:** `omlx-off` (54 GB, 40% pressure, no new swap).
  - **What's kept:** the config and its notebooks, so it can still be queued by hand. `run_queue.DROPPED` holds the reason, and `bench/queue.txt` repeats it.
- **Ollama with speculation off.** `draft_num_predict: 0` (per request or as a Modelfile `PARAMETER`) does
  not disable Qwen4's built-in MTP head in 0.40.22. The server applies it only to separate draft models, and
  the MLX runner's depth controller drafts regardless. The only switch is a request that asks for logprobs
  (or a JSON document), which parks the drafter but keeps it in step with the model and adds logprobs work.
  That isn't a clean "off" (tested 2026-12-11).
- **Ollama DFlash** (until 2026-12-13). No Qwen4 drafter was published for Ollama at first. Ollama published
  `qwen4:35b-a3b-dflash2-nvfp4` around 2026-12-11, and it was added as `ollama-dflash` (section 2.2).
- **MTPLX `mtp_batch`.** MTPLX refuses it for `qwen4_moe` (Qwen 3.6 packs only). It's unnecessary anyway: the
  default scheduler already batches with speculation on.
- **MTPLX `hyper`, `cooperative`, `mtp_cohort_experimental`.** They aren't the shipped default, and the probe
  showed them within a few percent of the default.

### 2.1 How oMLX speculates when requests are batched (0.8.6rc1)

Checked in oMLX's source on 2026-12-12. It decides how to read the oMLX results at concurrency 2 and 4.

- **DFlash batches for Qwen4.** The DFlash2 drafter replaces the MTP head as the source of drafts inside
  Lightning MTP's batched verify path (`omlx/speculative/dflash/__init__.py`). Verification, acceptance and
  cache rollback are shared. The `dflash_enabled` setting's documentation (`omlx/model_settings.py`) lists
  Qwen4 MoE among the models that "draft inside the batched engine". Lightning MTP and DFlash can't be on
  together (`mtp_enabled` and `dflash_enabled` are mutually exclusive).
- **Batching doesn't guarantee speculation.** Both speculate for a single request, and for a batch only when
  its requests' cache positions line up: "unaligned continuous batches fall back to standard decoding
  automatically" (`mtp_enabled`'s documentation). On top of that, a cost controller turns speculation off
  ("parks" it) for a batch when it measures it slower than plain decoding, then tries again after a
  cooldown. So at concurrency 2 and 4, part of the decoding may run without speculation. Telemetry counts
  the park and activate events per cell, and tokens per verify step shows how much speculation helped.
- **Some requests never speculate.** A request with non-neutral penalties, a grammar constraint, or
  logprobs falls back to plain decoding, so every constraint stays enforced. Penalty processors are only
  built at non-neutral values (`repetition_penalty != 1.0`, `presence_penalty != 0`,
  `frequency_penalty != 0` in `omlx/scheduler.py`), so our fixed settings (section 3.1) don't trigger it.
  The smoke run checks that speculative configs log their per-request `MTP[...]` lines.
- **A different, single-request path exists: `vlm_mtp`.** It's an assistant drafter for Gemma 4
  (`_route_to_vlm_mtp` in `omlx/scheduler.py`). It takes one request at a time and sends a request to plain
  batching if another is running or waiting. Qwen4 doesn't use it. On 2026-12-12 it was first misread as
  DFlash's path, which suggested oMLX DFlash couldn't batch; that was wrong. Telemetry counts any `vlm_mtp`
  log line as a check that it never runs.

### 2.2 Configs added on 2026-12-13

Checked after the first full run finished (2026-12-13 06:07). Of the configs left out, only Ollama DFlash had
become possible. Two runtimes had also shipped releases that target what the first run measured. All five
run every phase three times, in the same queue after the first run's lines (`bench/queue.txt`).

- **`ollama-dflash`.** Ollama 0.40.22 with `qwen4:35b-a3b-dflash2-nvfp4` (36 GB, manifest 43527c09f44f,
  published about 2026-12-11): an MLX build whose weights are NVFP4, with a DFlash2 drafter inside the model.
  - **Caveat:** its weights differ from `ollama-mtp`'s (`qwen4:35b-a3b`) and from every other config's. The
    pair doesn't isolate what DFlash adds on Ollama. Read it as Ollama's best Qwen4 option next to
    `omlx-dflash` and `mtplx-dflash`.
  - Still blocked: Ollama with speculation off (no release after 0.40.22 as of 2026-12-13).
- **`mtplx301-mtp`, `mtplx301-dflash`** (MTPLX 3.0.1, released 2026-12-11; the first run used 3.0.0).
  - **Why:** in the first run's agent phase, MTPLX served 13–26% of each Hermes prompt from cache at 2 and 4
    conversations at once (oMLX: 99–100%). That gave a median TTFT of 70–108 s against about 1 s on oMLX,
    and about 10× oMLX's wall time. `mtplx-dflash` hit only about 63% even with one conversation.
  - 3.0.1's notes list fixes to that machinery: SessionBank reference-lease accounting, history snapshot
    persistence for block-drafted (DFlash) trunks, longest-first SSD lookup, and 5–6 minute stalls between
    60K+ agent turns. Its Metal fixes mostly target M1–M3 or 8-bit packs, so little else should change on
    the M4 Max.
  - Same pack as 3.0.0 (`mtplx-v3/models/`), same arguments. Install: `mtplx-v301/` (own venv).
  - Still blocked: `mtp_batch` for `qwen4_moe` (not mentioned in 3.0.1). `mtplx-off` stays dropped: it was
    dropped for memory, which 3.0.1 doesn't address for this Mac.
- **`omlx086rc2-lmtp`, `omlx086rc2-dflash`** (oMLX 0.8.6rc2, released 2026-12-13; the first run used rc1).
  - **Why:** in the first run's decode phase, speculation helped only with one request (DFlash about 150
    tok/s per request against 118 with speculation off). At 2 and 4 at once it was no faster than off. rc2
    claims Qwen4 DFlash decodes up to 16% faster than rc1 (verifies sized by the draft's confidence), and 4–6%
    more throughput when two or more Qwen4 requests verify their drafts in one kernel.
  - rc2 loads draft models as 4-bit by default. The config keeps that shipped default, so
    `omlx086rc2-dflash` differs from `omlx-dflash` in the drafter's precision as well as the version.
  - Same weights and settings as rc1's configs. Install: `omlx-086rc2/` (source build, as rc1).
  - Not added: rc2 with speculation off, since rc2's changes are all to speculation.
- **Prefill too.** Neither release claims prefill changes on an M4, but all three phases run anyway, for a
  complete comparison (the user's choice, 2026-12-13).
- **Smoke run first:** `bench/queue-smoke-3.txt` (small cells, production up) and `bench/queue-smoke-4.txt`
  (100K at 4 at once and Hermes at 4 at once, production down), as for the first run.

## 3. Tests (phases)

Every config runs the same three phases, each as its own notebook.

### A. Prefill
- Cold cache, so no prefix reuse. A unique tag goes at the very start of the prompt (system prompt and first
  tool description, as before).
- Prompt sizes **8K, 25K, 50K and 100K tokens**, built from the real OpenClaw envelope plus public docs text.
- `max_tokens: 1`, thinking `off`.
- Concurrency 1, 2 and 4: N requests sent together, repeated so each cell has enough samples. 100K runs at
  concurrency 4 only if the smoke run shows the memory is there.
- Measures: time to first token (TTFT), and prefill tok/s per request and in total.

### B. Decode
- Short prompt (~1K tokens), reply cap of 1024 tokens (section 3.1), thinking `high` and `off`.
- Concurrency 1, 2 and 4.
- Measures: per-request decode tok/s, inter-token time, total tok/s across the batch, and speculation
  acceptance.

### C. Agent-shaped
- **Both envelopes**: OpenClaw's (~25–40K tokens) and Hermes's (~46–54K tokens, tool-call history), as built
  by `capture/make_jobs.py`.
- 4 conversations × 3 turns = 12 requests per cell, at every concurrency. At concurrency N, N conversations
  run at once and **each conversation sends its next turn only after the previous one finishes** (the Dec 11
  bug was sending turn 2 before turn 1 had answered). The work is the same at every N, so total wall time
  compares directly.
- Warm cache: each conversation's history is primed first (unmeasured), as an agent's would be.
- Session headers follow each agent's real behavior:
  - OpenClaw sends `x-session-affinity`, because its production model entry sets
    `sendSessionAffinityHeaders: true`.
  - Hermes sends it too, since 2026-12-12: its `session_affinity_header` setting (opt-in, and it takes a
    header name) was set to `x-session-affinity` on the `omlx-macstudio` provider.
  - oMLX ignores the header. MTPLX reads it, so both agents' jobs exercise MTPLX's session bank.
- Thinking `high` and `off`. Reply cap 1024 tokens (section 3.1).
- Measures: per-turn TTFT, split into queue wait and prefill where the runtime reports it, decode tok/s, total
  wall time for the 12 requests, and total tok/s.

### 3.1 Fixed request settings (every runtime)

| Setting | Value |
|---|---|
| Reply cap | **1024 tokens** (prefill: 1). On Dec 11, thinking `high` spent a median 429 of 512 tokens on reasoning in Hermes jobs (119 in OpenClaw jobs), so 512 barely reached the answer. 1024 covers both phases for both envelopes, and acceptance differs between reasoning and answer text. |
| Sampling | `temperature` 1.0, `top_p` 0.95, `top_k` 20, `min_p` 0, `presence_penalty` 0, repetition penalty 1 (Qwen4's published defaults), sent explicitly on every request |
| Seed | Fixed per job (derived from the job id), where the runtime honors it. Batching can still change results, so the seed reduces variation, not removes it. |
| Thinking | `high` or `off`: `reasoning_effort` on oMLX and MTPLX, `think` on Ollama |

API used: oMLX and MTPLX take these on their OpenAI endpoint (`/v1/chat/completions`). Ollama's OpenAI endpoint drops `top_k` and `min_p`, so Ollama requests use its native `/api/chat` with the same values in `options`. The smoke run checks each runtime's logs to confirm the values were applied.

Context window: **131072 tokens on every test server**, so 100K prompts fit. Production's oMLX uses 128K.

Server settings (agreed 2026-12-12):
- **Request limit 4 on every runtime**, since the tests never send more: oMLX `--max-concurrent-requests 4`,
  Ollama `OLLAMA_NUM_PARALLEL=4`; MTPLX's own limit (16 lanes) is above 4. Production oMLX allows 8.
- **KV cache at full precision everywhere.** Ollama runs with its default f16 KV cache, set explicitly, not
  the home-lab LaunchAgent's `q8_0`, so it's on the same terms as oMLX and MTPLX. Flash attention is on.
- **Fresh prompt caches per server start, deleted after its notebook.** Each start gets empty cache folders
  (oMLX's paged SSD cache, MTPLX's SSD session bank); after the notebook their sizes are recorded and the
  folders deleted. Nothing carries over between notebooks. oMLX keeps production's 12 GB hot cache.
- **Short unmeasured warm-up after each start:** a load check, then one short request at each concurrency
  (1, 2, 4), so first-request kernel compiles don't land in the first measured cell.
- Each server starts with a clean environment: only the variables it needs, so nothing in a shell or
  LaunchAgent changes its settings.
Ollama's `OLLAMA_CONTEXT_LENGTH` may be divided across its 4 parallel slots; the smoke run checks this.

## 4. Metrics and telemetry

Client side, every request: send time, the timestamp of **every streamed token**, the usage block (prompt,
cached, completion and reasoning tokens), finish reason and errors. An error includes `finish_reason:
"error"`, which the old harness silently counted as success. Derived: TTFT, decode tok/s, inter-token time,
end-to-end time, plus per-second throughput curves for each request and in total.

System, sampled every second during each unit:
- `macmon`: total, CPU, GPU, Neural Engine and RAM power in watts; CPU and GPU temperatures; GPU utilization
  and clock; per-core CPU activity; memory, swap and pressure; disk and network rates; fans.
- The server process's resident memory and CPU share (`ps`).
- Cache folder sizes before and after each unit.

Runtime side:
- **Ollama:** `speculative decode stats` log lines (acceptance, draft depth); `/api/ps`.
- **oMLX:** its MTP and DFlash stats log lines; cache hits.
- **MTPLX:** `/v1/mtplx/snapshot` polled every second (active lanes, batch size, `verify_width`, drafted and
  accepted tokens, memory).

Acceptance is defined differently by each runtime, so each one's raw numbers are stored and, where possible,
also converted to a common measure: tokens produced per verify step.

## 5. Structure: units, notebooks, queue

**Unit** = one config × one phase × one cell (concurrency, thinking, size or envelope) × one repetition.
Each unit writes its own folder under `runs/v2/<config>/<phase>/<cell>/r<n>/` with a `done` marker.

```
qwen4/bench/              shared library: servers, request engine, telemetry, units, done markers
qwen4/notebooks/
  omlx-lmtp/   prefill.ipynb  decode.ipynb  agent.ipynb
  mtplx-dflash/ ...
  ...                      one folder per config; a new config = copy a folder, edit its config cell
  analysis.ipynb           reads every summary and compares whatever exists
qwen4/bench/queue.txt     the notebooks to run, in order
```

- **Headless runner:** `bench/run_queue.py` runs the queue's notebooks one by one with
  `jupyter nbconvert --execute`, one test server at a time on :8003 (Ollama on its own port).
- **Stop:** `touch runs/v2/STOP` makes it exit after the current unit. Killing it loses only the unfinished
  unit.
- **Resume:** run it again; finished units are skipped. The queue file can be edited between notebooks.
- **Progress:** `runs/v2/status.json`, shown live in a terminal tab and by a notebook cell. It gives the
  current notebook and unit, units done out of the total, the elapsed time and an estimate of the time left.
- **Order:** repetition 1 of every config, then repetition 2, then repetition 3, so stopping early still
  leaves a full comparison. Within a repetition, each config's three notebooks run back to back. Each
  notebook starts its own server, so every phase gets fresh caches (section 3.1); a start took 2–24 s on
  2026-12-12.
- **Repetitions: 3.** The spot check `omlx085-lmtp` runs phases B and C once, against rc1's
  `omlx-lmtp`.

## 5.1 Status and results dashboard (local web app)

A small web app in the repo, `qwen4/dashboard/`, shows run status and results. It runs on the Mac Studio and
is reachable from the local network.
- **Backend:** a small Python server (standard library) that reads `runs/v2/status.json` and the per-unit
  summary files, and serves them as JSON plus the built frontend. It's read-only: no controls, and it never
  serves reply text, prompts or anything from `private/`.
- **Frontend:** React (Vite), built to static files that the backend serves.
- **Status:** current notebook and unit, units done out of the total, the time left, failures, and live
  telemetry (power, temperatures, memory).
- **Results:** the comparison charts (prefill, decode, agent-shaped by concurrency, speculation acceptance,
  power and temperature).
- **Network:** it listens on the LAN (port 8790), so anyone on the home network can see summary numbers.
  It polls lightly (one read every few seconds) so it doesn't disturb measurements, and its CPU use is
  recorded alongside the other telemetry.

## 6. Production during a window

- `ops/ops.sh down` and `up` as before: OpenClaw gateway suspended, Hermes gateway stopped, production oMLX
  (:8002) stopped, and a watchdog that restores production at a deadline.
- Added: stop the **Ollama.app** server (port 11434, starts at login) during the window. Otherwise it could
  load a model mid-run. `down` quits the app, since it restarts a killed server; `up` reopens it only if
  `down` quit it. `Server.start` refuses to start while :8002 or :11434 is listening.
- `ops/ops.sh hold` keeps production down between back-to-back notebooks.
- Known: the Hermes gateway may get relaunched about 1 s after a stop by its desktop app. That's harmless,
  since it only targets :8002.

## 7. Data policy

- **Committed:** notebooks, with graphs and summary tables in their outputs, and per-unit summary data
  (metrics and telemetry as CSV or JSON, no text).
- **Never committed:** `runs/` raw request logs, reply or reasoning text, and `private/` (real prompts). The
  library never prints reply text, so notebook outputs can't leak it, and a pre-commit check fails if a
  committed file contains a text field.

## 8. Before the full run

1. Review this doc together, then review the code in pieces: request engine, workloads, telemetry, servers,
   runner, notebooks, dashboard.
2. **Dry run** (no servers, a few seconds): the runner lists every unit it would run, in order, with its
   settings and output folder, checks that every input file exists, and prints the time estimate. It runs
   nothing.
3. **Smoke run** (~30 min): one small unit per config and phase, with production running. It checks the
   pieces work, that 100K fits at concurrency 4, Ollama's per-slot context, and the time per unit. We look at
   the numbers together.
3. Full run in a window you choose.

## 9. Time estimate (rough, to be replaced by the smoke run's numbers)

| Per config, per repetition | Estimate |
|---|---|
| Prefill: 4 sizes × 3 concurrency (~2M prompt tokens cold) | ~20–25 min |
| Decode: 3 concurrency × 2 thinking | ~3 min |
| Agent: 2 envelopes × 3 concurrency × 2 thinking (12 cells), 1024-token replies | ~40–55 min |
| Server start and stop | ~3 min |
| **Total** | **~65–85 min** |

7 configs × 3 repetitions ≈ **23–30 h**, plus ~1 h for the 0.8.5 spot check. After the smoke run and the `mtplx-off` drop, 6 configs: about **26 h** (`run_queue --dry-run`). MTPLX's long-context
concurrency could push this up: on Dec 11 its 4-at-once cells with real prompts were 3–7× slower than
oMLX's. Each repetition stands alone, so the run can be split across nights.

The first run took 26.5 h (2026-12-12 03:35 to 2026-12-13 06:07). The five added configs (section 2.2): about
**23.6 h** by `run_queue --dry-run`, using each one's predecessor's measured times (`Config.like`). That's an
upper bound if MTPLX 3.0.1's cache fixes work: MTPLX's agent phase is about 100 min of each repetition's
~5 h.

## 10. Decisions log

- 2026-12-11: 3 repetitions; reply cap 1024; one fixed set of sampling settings for all runtimes; Ollama
  without speculation left out (section 2); a status and results page (section 5.1).
- 2026-12-11: the page is a local web app (Python backend, React frontend) on the LAN instead of a Claude
  artifact; a dry run and a test execution come before the trials (section 8).
- 2026-12-12: Hermes's production config now sends `x-session-affinity`, so Hermes-style jobs send it too
  (section 3C).
- 2026-12-12: server settings: request limit 4, full-precision KV (Ollama f16), fresh caches deleted after
  each notebook, short warm-up (section 4).
- 2026-12-12: one server start per notebook (not per config and repetition), so each phase starts with
  fresh caches. Starts measured 2–24 s.
- 2026-12-12: oMLX DFlash batches for Qwen4 (an earlier reading said it couldn't). How much speculation
  runs when requests are batched is measured per cell (section 2.1).
- 2026-12-12: `mtplx-off` dropped from the full run after the smoke run: 100 GB and 91% memory pressure on
  `hermes-c4-high`, with swap growing (section 2). `omlx-off` stays as the baseline. Full run: 56 notebook
  runs, about 26 h.
- 2026-12-13: first full run finished at 06:07: 56 notebook runs, 558 units, no failures.
- 2026-12-13: five configs added (section 2.2): `ollama-dflash`, `omlx086rc2-lmtp`, `omlx086rc2-dflash`,
  `mtplx301-mtp`, `mtplx301-dflash`. All phases (prefill included, the user's choice), 3 repetitions, about
  23.6 h. The dashboard shows them, with hollow markers for the newer runtime versions.
