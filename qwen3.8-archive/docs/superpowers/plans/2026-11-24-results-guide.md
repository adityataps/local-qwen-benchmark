# Digestible Results Guide Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a four-page plain-language guide to the benchmark in the repo and the vault, and archive the existing vault notes unchanged.

**Architecture:** The repo pages under `docs/guide/` are canonical. The vault pages carry the same content, with wikilinks and attachment embeds instead of relative links. Five existing supporting vault notes move to `Archive/` byte-for-byte. Export scripts that write those notes by path are pointed at the archive.

**Tech Stack:** Markdown (GitHub + Obsidian), Python 3 stdlib for verification scripts, `unittest`.

**Spec:** `docs/superpowers/specs/2026-11-24-results-guide-design.md`

## Global Constraints

- Numbers only from committed `results/*/README.md` and `results/*/*.json`; no private prompt, answer or path text.
- Vault: keep draft basename `Two Agents, One Qwen - Batching vs MTP on a Mac Studio`; new basenames unique vault-wide; attachments referenced from `Attachments/` by filename; no symlinks; vault never pushed.
- Existing notes and result READMEs are not rewritten; only "Start here" lines are added to the draft, `README.md`, `results/README.md`, and the Blog Index entry.
- No git commit until the author asks.

## Review Focus

1. A wikilink in a moved or new note that no longer resolves (Obsidian resolves by basename; a duplicate basename anywhere in the vault makes it ambiguous) → Task 3 link check covers all notes in the post folder.
2. A guide number that disagrees with the snapshot (typo, wrong row) → Task 1 number cross-check.
3. A relative link in `docs/guide/*.md` that breaks on GitHub → Task 1 link check.
4. A moved note silently altered → Task 3 SHA-256 before/after check.
5. Re-running an old export script recreating notes at the folder top level → Task 2 tests.

---

### Task 1: Repo guide pages

**Files:**
- Create: `docs/guide/README.md`, `docs/guide/findings.md`, `docs/guide/results.md`, `docs/guide/background.md`
- Modify: `README.md` (insert a "Start here" line under the H1), `results/README.md` (same)
- Create (scratchpad, not repo): `check_guide.py`

**Interfaces:**
- Produces: the four pages' content, which Task 3 copies; section headings stay identical across both copies.

Page content (from the spec):
- `README.md`: story paragraph; trial timeline table (#0 Nov 20–21 short probe; #1 incomplete four-engine, invalid; #2 native-kernel A/B; #3 metadata repair, zero acceptance; #3b norm fix; #4 final five-configuration; #5 warm replication + agents) with links to each `results/` dir; glossary (five config IDs, `ollama-ar` caveat, AR, MTP, C1/C2/C4, backlog, envelope, cold/warm, makespan, TTFT); "How to read the numbers" (8192 = 16×512 tokens in 57/60 final-comparison backlog trials and 45/45 warm-replication trials, so tok/s ≈ 8192 ÷ makespan; cold ≈ 70–75% prefill); page map.
- `findings.md`: six findings with mechanism; anomalous rows (MTPLX AR warm C1 cold ×3; warm C-levels not independent; Nov 23 vs Nov 24 prompt bytes differ; Ollama different weights); caveats; suggested post outline.
- `results.md`: tables copied from snapshots: cold matrix, queue-inclusive TTFT, singles, pairs, three-run warm, serial-vs-batched, quality, speculation counters, native-kernel A/B, MTP repair + norm diagnostic, agent check. One "How to read" line above each.
- `background.md`: batching vs MTP; prefill vs decode (compute- vs bandwidth-bound); Ollama 0.40.16 serialization; checkpoint portability (n-gram view, conv rename); MTP shape failure → 6 overrides → zero acceptance → norm fix; cache-isolation flaws (dropped tool schemas, nonce after tools prefix).

- [ ] **Step 1: Write `check_guide.py <files…>`** — exits non-zero if (a) any relative Markdown link target doesn't exist, or (b) any decimal number with ≥2 decimals in a guide file appears in none of `results/**/README.md` / `results/**/*.json` (as text, or as a JSON number rounded to 2 dp).
- [ ] **Step 2: Run it on an empty stub to confirm it runs**; Expected: exit 0.
- [ ] **Step 3: Write the four pages and the two "Start here" lines.**
- [ ] **Step 4: Run** `python3 -I check_guide.py docs/guide/*.md README.md results/README.md`; Expected: exit 0, no unmatched numbers (derived ratios like 1.74× have 2 dp and do appear in the vault draft; any other derived values are given with ≤1 dp or whitelisted in the script with their derivation).

### Task 2: Archive-aware export paths

**Files:**
- Modify: `scripts/finalize_followup.py` (lines 174, 187, 195, 226), `scripts/finalize_warm_replications.py` (lines 46, 52–53), `scripts/sync_results.py:54`, `scripts/sync_mtp_results.py:40`
- Test: `tests/test_finalize_followup.py`, `tests/test_warm_finalization.py`

**Interfaces:**
- Produces: `ARCHIVE = 'Archive'` and `def supporting_note(folder: Path, name: str) -> Path` in `scripts/finalize_followup.py`, returning `folder / ARCHIVE / (name + '.md')`. The draft (`POST`) stays at `folder / (POST + '.md')`.

- [ ] **Step 1: Update test fixtures** so supporting notes live under `post/'Archive'/…`, and add an assertion in each test that no `Qwen benchmark - *.md` file is created at the folder top level.
- [ ] **Step 2: Run** `.venv/bin/python -m unittest tests.test_finalize_followup tests.test_warm_finalization -v`; Expected: FAIL.
- [ ] **Step 3: Add `supporting_note` and route the listed paths through it**; the `sync_*` scripts insert `Archive/` into their literal paths.
- [ ] **Step 4: Run the full suite** `.venv/bin/python -m unittest discover -s tests`; Expected: all pass.

### Task 3: Vault reorganization

**Files (vault post folder):**
- Move unchanged → `Archive/`: `Qwen benchmark - Experiment results.md`, `- Final comparison.md`, `- Remaining tests.md`, `- Research.md`, `- Warm replications and agent validation.md`
- Create: `Qwen benchmark - Overview.md`, `- Findings.md`, `- Results tables.md`, `- Background.md` (frontmatter style of existing notes: `created`/`modified: '2026-11-24'`, tags `blog, llm, benchmarks`, `status: guide`, `type` overview/findings/results/research, `post: "[[Two Agents, One Qwen - Batching vs MTP on a Mac Studio]]"`)
- Modify: draft (insert a `> [!tip] Start here` callout linking the Overview, directly after the repository line); `../Blog Index.md` (entry points at `[[Qwen benchmark - Overview]]`)
- Create (scratchpad): `check_vault.py`

- [ ] **Step 1: Back up** the post folder and Blog Index to the scratchpad; record SHA-256 of the five notes.
- [ ] **Step 2: Write `check_vault.py`** — for every `[[target]]` / `![[target]]` in the post folder (recursively) plus Blog Index, exactly one file with that basename exists in the vault (`.md` or attachment); also verifies the recorded SHA-256s.
- [ ] **Step 3: Confirm new basenames are unused vault-wide** (`find` for each).
- [ ] **Step 4: Move the five notes; create the four pages** from Task 1 content, converting repo links to wikilinks (archive notes) or GitHub URLs (results dirs), and embedding `![[Qwen benchmark 2026-11-24 - throughput.png]]` / `warm-replication.png`; add the draft callout and index line.
- [ ] **Step 5: Run** `python3 -I check_vault.py`; Expected: zero unresolved/ambiguous links, all hashes match.

### Task 4: Final check and handoff

- [ ] **Step 1: Re-run** Task 1 and Task 3 checks and the unit suite; report results.
- [ ] **Step 2: Show `git status`**; leave uncommitted and ask the author about committing.
