"""Qwen4 serving benchmark, version 2: the library the notebooks use to run and record the tests.

The question this answers: which runtime should serve Qwen4 to the local Hermes and OpenClaw agents? It
compares oMLX, MTPLX and Ollama, each in its fastest form and with speculative decoding off, on prefill
speed, decode speed and throughput under parallel requests. The full design is in
``docs/Qwen4 - Benchmark v2 Design.md``; section numbers in these docstrings refer to it.

Reading the code
----------------
Read the modules in this order. Each one only uses the ones above it.

    client        Sends one streaming chat request to a runtime and records its timing, token
                  counts and any error. Start here.
    workloads     Defines the cells of each test (for example "25K prompt, 2 requests at once") and
                  builds the exact requests each cell sends.
    drive         Sends a cell's requests at the cell's concurrency: batches for prefill and decode,
                  ordered conversations for the agent-shaped test.
    telemetry     Background samplers for the machine (macmon), the server process and the runtime's
                  status endpoint; speculation stats per cell; summaries. Independent of the three above.
    servers       The eight test server configs, and Server, which starts one in a fresh working
                  folder, runs the load check and warm-up, and stops it. Uses client and telemetry.
    units         One unit = config x phase x cell x repetition: runs it with telemetry, writes its
                  files, its done marker and its committed summary. run_phase is one notebook's work.
    run_queue     Runs bench/queue.txt's notebooks in order with nbconvert: skips finished ones, stops
                  on runs/v2/STOP, writes runs/v2/status.json. --dry-run lists and checks everything.
    make_notebooks  Writes the 23 phase notebooks (notebooks/<config>/<phase>.ipynb) from one template.
    build_inputs  A one-time script that builds the prefill and decode prompts. Not imported by the
                  others.

Still to come: the dashboard and analysis.ipynb.

How the pieces fit
------------------
One notebook runs one test (phase) for one runtime config::

    servers.Server(servers.CONFIGS[name]).start()  -> a fresh test server; then load_check, warm_up
    workloads.cells("decode")                      -> the 6 decode cells
    workloads.batches(cell, rep=1)                 -> that cell's requests, grouped in batches
    drive.run_batches(runtime, batches, on_result) -> sends them; on_result saves each Result
    client.send(runtime, request)                  -> one request, used by drive

Words used throughout
---------------------
    runtime       A test server: oMLX, MTPLX or Ollama, at a base URL (``client.Runtime``).
    config        A runtime plus its settings, such as "omlx-dflash" (design doc, section 2).
    phase         One of the three tests: ``prefill``, ``decode``, ``agent``.
    cell          One measured setting within a phase (``workloads.Cell``).
    repetition    One full pass over every cell. Each config runs 3. Written ``rep`` or ``r1``.
    job id        A request's stable name, such as ``r1/decode/c2-high/b0.1/d02``. It also sets the
                  request's random seed, so every runtime gets the same seed for the same request.
    envelope      An agent's system prompt and tool list, OpenClaw's or Hermes's.
    cold / warm   Whether the runtime's prompt cache can reuse anything: prefill and decode requests
                  are made cold; agent turns are warm (their shared history is cached first).
    speculation   Speculative decoding: a small drafter (MTP head or DFlash2) guesses several tokens
                  and the model checks them in one step. It changes speed, not the output's distribution.

Data handling
-------------
Prompts and reply text come from real agent sessions, so they stay in ``private/`` and ``runs/`` and are
never committed. Only summary numbers are committed (section 7).

Tests
-----
Run from the ``qwen4/`` folder. They use fake servers and made-up inputs, never ``private/``::

    uv run python -m unittest discover -s bench/tests
"""
