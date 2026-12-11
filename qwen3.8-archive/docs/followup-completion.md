# Completing the November 24 study

The primary pipeline uses frozen source commit `8d42db4`, five configurations, fresh run IDs `20261124-final-main` / `20261124-final-warm`, and the passed `20261124-omlx-mtp-norm-diagnostic` acceptance proof. Collection runs on the Studio in `~/Dev/Repos/local-qwen-benchmark`. The older `~/Dev/Experiments/` jobs and their evidence remain unchanged.

Reporting and publication use a separate checkout at `~/Dev/Repos/local-qwen-benchmark-publishing`, so preparation cannot change the active timing source. The finalizer is an explicit action:

```sh
.venv/bin/python scripts/finalize_followup.py \
  --project "$HOME/Dev/Repos/local-qwen-benchmark" \
  --execute --watch --publish
```

Without `--execute`, the command only reads status. It waits for the expected completed main/warm/judge/analysis stages, then runs the actual-agent notebook, validates and exports the numeric snapshot, builds the report and standalone figures, executes the public analysis notebook, and runs the unit suite. The export checks latest-attempt restoration, cache/token audits, exact condition/request coverage and judge reconciliation. A failed integration attempt is recorded separately and cannot become a serving-performance claim.

Publication is limited to the existing private `adityataps/local-qwen-benchmark` repository, with explicit result/document paths. Normal non-force pushes update the work branch and then `main`; a changed remote, dirty publishing checkout, rejected push or failed validation stops the process. Protected user configurations and original model/runtime files are not rewritten. The Obsidian update preserves draft metadata, makes a backup, and saves the final report beside the post. Figures go in the vault's existing `Attachments/` directory. The finalizer never runs Git commands in the vault.

The same explicit command resumes an interrupted finalization. Its checkpoint binds the completed pipeline, generated file hashes and results commit. It accepts only the nine named snapshot files and two repository README paths. Known generated files can be adopted after validation-only execution, and a rejected second push or interrupted vault write can resume without duplicate commits or repeated note text. Changed evidence, unrelated edits and divergent remote history stop the transaction. The finalizer holds a separate writer lock while waiting and stops if its checked-out source changes.

The final snapshot should contain 245 measured conditions and 1,515 request metric rows: three cold-backlog repetitions at client concurrency 1/2/4, five matched singleton/pair repetitions, full C1 plus matched-subset C4 quality responses, and one separate warm replay per condition. Old kernel-study data is not pooled with the changed isolation protocol. Claude sees only screened synthetic task/reference/answer data, under the existing $4 ceiling.

The restricted integration check uses real Hermes AIAgent and OpenClaw `agent exec` loops against the restored production MTPLX endpoint. Only file reading is exposed; workspaces contain synthetic fixtures. A loopback relay checks that each value was absent from the initial prompt, appeared in a later tool-result message, and reached the final response. A barrier synchronizes first LLM requests. Startup/tool-call timing is retained only as integration evidence, not an engine ranking. No messages are delivered to external channels.

The probe's saved summary is recomputed from retained launch, relay, fixture and final-response receipts before export. Protected configuration snapshots must verify unchanged state even when an agent task fails. A missing or altered receipt cannot be presented as a negative task result with verified integrity. Measured-workload MTP counters retain their server-specific scopes: oMLX log segments, MTPLX's latest completed request at trial end, and Ollama's observed request summaries. Required telemetry files cannot be silently omitted; unavailable individual counters remain null.

Raw evidence and executed notebooks remain local and ignored. Status is durable in the Studio project's `pipeline-status.json`, `followup-status.json` and `postprocessing-status.json`. Local mirroring catches up after a sleeping Mac reconnects. Optional C8, longer-context and larger accuracy studies are separate extensions.
