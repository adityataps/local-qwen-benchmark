# MTP Metadata Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. The user approved execution; no additional approval handoff is required.

**Goal:** Prepare and validate a weight-preserving metadata repair for the current oMLX MTP loading failure.

**Architecture:** An offline builder creates a new model view. A standalone queued validator reuses the receipt-backed host/client harness from this separate checkout, enables MTP only for its own engine and writes a compatibility report.

**Tech Stack:** Python standard library, existing MLX/oMLX environment, existing benchmark client.

**Spec:** docs/superpowers/specs/2026-11-23-mtp-metadata-repair-design.md

## Global Constraints

- No writes to the active benchmark checkout, environments or original model.
- Preserve every tensor payload; use symlinks and only change the new config.
- Wait for original main/warm timing and service restoration before any new inference.
- One backend at a time, shared host lock and durable restoration receipts.
- Synthetic prompts only; no paid grading or new checkpoint download.

## Review Focus

- Stale or malformed headers must fail before creating a misleading repaired view.
- A request to repair the source or overwrite an existing destination must fail.
- A queue must not start against changed run IDs or incomplete timing/restoration.
- A loaded MTP toggle must not be mistaken for measured draft activity.
- Failure must retain evidence and restore the current deployment.

### Task 1: Offline metadata repair

**Files:** qwen_bench/mtp_repair.py, tests/test_mtp_repair.py.

**Interfaces:** `create_view(source, destination, proposal) -> manifest`; `mtp_activity(log_text) -> list`.

- [ ] Write filesystem fixtures with literal mixed packed shapes; require the new config to construct matching layouts, original bytes unchanged, tensor files samefile, and stale/unsupported/existing/source destinations rejected. Test final-per-UID MTP counter parsing and missing activity.
- [ ] Run tests and observe missing implementation failures.
- [ ] Implement header-only inference, input-hash guards, copied config, symlinked view and completion manifest; implement explicit counter parsing.
- [ ] Run the whole suite, create the real new view without loading it, and verify its six overrides and symlink identities. Commit.

### Task 2: Queued compatibility validation

**Files:** qwen_bench/mtp_validation.py, scripts/run_mtp_validation.py, qwen_bench/host.py, tests/test_mtp_validation.py.

**Interfaces:** consumes Task1 manifest and activity parser; `prior_ready(project, main_id, warm_id) -> bool` gates inference. The existing engine context accepts explicit oMLX model directory and MTP mode; defaults remain unchanged.

- [ ] Test running/changed/incomplete/failed restoration states and final readiness with literal fixture records. Observe failure before implementation.
- [ ] Implement the small engine settings extension in this checkout and a standalone queued validator with synthetic C1/2/4 jobs, objective checks, draft evidence, status/report and finally restoration.
- [ ] Run the whole suite and syntax checks; sync this checkout separately. Queue the validator after the exact current pipeline. Verify the queue is waiting and the original checkout/manifest is unchanged. Commit.
- [ ] Request a fresh review of this repair branch; fix significant findings with regression tests. Inspect eventual live results before claiming MTP compatibility is fixed.
