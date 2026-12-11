# Warm replication and agent probe implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement inline, with one final fresh review.

**Goal:** Complete the user's approved follow-ups: repair/rerun the actual mixed-agent file-tool probe and add two matched warm repetitions.

**Architecture:** Keep original runs and public snapshots immutable. The probe uses a run-only OpenClaw presentation override; timing reuses the original frozen harness and checkpoint under fresh run IDs, with rotated engine block order. Export the original warm run plus two new runs as a separate three-repetition snapshot.

**Tech Stack:** Python unittest, existing Jupyter controller, loopback relay, SSH, existing MLX/Ollama runtimes.

**Spec:** User approval “let’s do 1 and 2”; workload and isolation rules in `docs/spec.md` and the completed final comparison.

## Global constraints

- No production config, weights, runtime or historical-run edits; no additional cloud grading.
- Only read_file/read execution and local Qwen for the bounded agent probe; retain proof of both tool round trips and synchronized dispatch.
- Original warm C1/C2/C4 sequence, priming, prompts, tools, sampling, output caps, runtimes and cache policies remain fixed. Rotate engine order only; retain all cache counter states, including non-reuse.
- Use the host lock and notebook controller; verify restoration before another stage. Do not mix diagnostic agent calls into timing.
- Raw messages remain ignored. Export numeric allowlists; normal authorized pushes to private main and backed-up per-post Obsidian updates only.

## Review focus

Unexpected OpenClaw wrapper schemas; forged or missing integration receipts; stale/mismatched warm inputs or provenance; incomplete condition/telemetry/cache coverage; incorrect pooling or false warm-cache/accuracy claims.

## Task 1: Probe repair and actual rerun

**Files:** `scripts/check_agent_integration.py`, `tests/test_agent_integration.py`.
**Interface:** Existing `openclaw_command(url, fixture)` and `verify_saved_integration(project, summary)`.

- [x] Reproduce outgoing schema without a model call; trace installed runtime/docs to the default Tool Search layer and implicit skills_read grant.
- [x] Watch regression tests fail for absent run-only `tools.toolSearch: false` / skills_read denial; implement the overrides and pass tests.
- [x] Verify the real outgoing schema is exactly read; rerun both real frameworks under fresh run ID and require saved receipt verification.

## Task 2: Warm repetitions and reconciliation

**Files:** New `scripts/export_warm_replications.py`, tests; follow-up snapshot/notebook/report after collection.
**Interface:** Reuse frozen `run_experiment(stage='warm')` through `scripts/run_notebook.py`; reuse numeric measurement/provenance helpers for each verified run.

- [x] Test incomplete/changed run rejection and exact three-run coverage; implement validated export and per-configuration median/range summaries.
- [ ] Run IDs `20261124-warm-repeat-1` / `20261124-warm-repeat-2`; rotate original five-engine order by one/two places, keep concurrency order C1,C2,C4 and one fresh engine process per block.
- [ ] Reconcile frozen source/prompts/tasks/proof, runtime/model/kernel hashes, priming and request payloads, all 45 warm conditions/720 requests, telemetry and restoration. Retain cache state per condition.
- [ ] Run suite and offline notebook QA; one fresh review, fix Important findings once, export/push separate numeric snapshot, update Obsidian without altering historical conclusions.

Collection started November 24 at 19:17 UTC after the agent probe passed. Reporting code,119 unit tests and synthetic offline notebook/figure QA pass. One independent review found no Critical, Important or actionable Minor findings; actual three-run export/publication remains gated on completion of both new warm runs.
