# oMLX MTP metadata repair

Approved in conversation: “I'm up for the metadata repair.” Use the existing 125B checkpoint and the proposed six affine 8-bit/group-64 MTP overrides. Keep the other seven packed MTP modules at 4-bit/group-32. Derive layouts from the actual headers and logical dimensions and require the approved config/header hashes to match.

Create a separate model view with copied config and symlinks to unchanged files. Add overrides to both quantization sections. Preserve the original model, active benchmark source, native environment and current service configuration. Refuse stale inputs, unsupported layouts and an existing destination. Record source hashes and file identities in a repair manifest.

Approaches considered: metadata repair preserves the existing tensor payloads and avoids a new download; an oMLX-oriented checkpoint adds about 108 GB and changes quantization; editing the live checkpoint would invalidate the running comparison. The user chose metadata repair. No alternate checkpoint download or runtime upgrade is needed.

Develop in a separate checkout. Reuse the native oMLX build and benchmark client environment. Do not load another model or run GPU work during the ongoing baseline/native benchmark. A queued validator waits for that pipeline to terminate, requires both timing stages and successful restoration, then acquires the existing host lock.

Validation uses fresh AR and MTP engines on the repaired view, synthetic prompts at concurrency 1/2/4, exact integer/JSON checks, output agreement and actual MTP draft/acceptance log counters. Lack of MTP evidence at concurrency 1 fails validation; fallback at higher concurrency is recorded explicitly. A load error or bad reference answer stops and preserves evidence. No paid judge calls are needed for this compatibility smoke test. Timing numbers are smoke-test observations, separate from the full benchmark.

Use receipt-backed shutdown/restoration on success or failure. Save raw responses, logs, cache/token audits, mode settings, a status file and report. A prepared view is not a validated repair. Successful validation means the tested load/generation path worked, not proof of general accuracy or complete batching support.
