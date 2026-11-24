# November 24 warm replay and agent follow-up

The completed study remains in `results/2026-11-24-final-comparison/`. Its cold matrix, single warm replay, failed initial agent probe and Claude judgments are preserved.

The user approved two follow-ups: repair/rerun the restricted real-agent probe, and add two matched warm repetitions. No new cloud grading or model/checkpoint/runtime changes are part of this work.

## Agent probe

Installed OpenClaw 2026.11.5 automatically enables Tool Search when `tools.toolSearch` is unset, adding `dispatch_action`, `tool_describe` and `tool_search` schemas. Its read policy also implicitly grants `skills_read`. Capture-only loopback diagnostics reproduced both behaviors without forwarding requests to a model. The run-only override sets `tools.toolSearch: false` and denies `skills_read`, preserving the existing sole `read` execution grant and relay guard. The production config is not written.

Fresh run `20261124-actual-agent-integration-rerun` passed on November 24: each real CLI made two model requests with one request carrying a tool result, returned its distinct synthetic fixture exactly, and had zero rejected schemas. First dispatches differed by approximately 0.096 ms. Before/after protected configuration hashes matched. Raw receipts and the executed notebook are private; the public snapshot contains numeric outcomes only. This validates restricted concurrent submissions/tool round trips against serial production MTPLX, rather than parallel GPU decoding or full-toolset/GUI operation.

## Repeated warm collection

The original Studio timing project at `~/Dev/Repos/local-qwen-benchmark` retains source `8d42db4`. Its notebook controller and eight frozen core-module hashes remain unchanged. New run IDs are `20261124-warm-repeat-1` and `20261124-warm-repeat-2`. Both reuse the original frozen envelopes, tasks, priming, generation settings and cache policies. Engine order rotates by one/two positions; the original C1/C2/C4 order and within-block cache carryover stay fixed. Each run uses a fresh process per engine block under service isolation and the existing host lock, then verifies restoration.

The three-run snapshot has 45 measured conditions and 720 requests; 30 conditions/480 requests are new. The exporter reconciles the latest completion/restoration events, every receipt, exact condition/request coverage, priming and payload identities, frozen inputs, runtime/model/kernel/overlay proof and host telemetry. Cache-enabled describes the requested policy: actual cache states remain explicit, including non-reuse. Summaries report medians and observed ranges, rather than confidence intervals. No quality results are inferred from speed.

## Completion

Collection status is `replication-status.json` in the Studio project. Reporting uses the separate Git checkout `~/Dev/Repos/local-qwen-benchmark-followup`, avoiding active timing-source edits. After review and source verification, the explicit completion command is:

```sh
.venv/bin/python scripts/finalize_warm_replications.py \
  --project "$HOME/Dev/Repos/local-qwen-benchmark" \
  --execute --watch --publish
```

Default execution without `--execute` reads status only. The watcher requires the successful agent probe and both completed warm notebooks, independently revalidates retained agent receipts, builds the numeric snapshot/figure, executes the offline `notebooks/WarmReplication.ipynb` and runs the suite before publication. Its six named snapshot files plus two repository README paths form an explicit staging contract. SHA-bound artifact checkpoints and ordinary non-force Git pushes allow safe retry. The result is pushed to the existing private main, then exported into a separate backed-up Obsidian note beside the blog draft. Original notes and snapshots remain historical evidence. The vault is never pushed by this workflow.
