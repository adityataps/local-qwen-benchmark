# Explicit MTP norm-convention overlay

This is an isolated follow-up to the six-module quantization metadata repair. It addresses a separate numeric mismatch without changing any checkpoint tensor files. Preparation alone does not establish positive draft acceptance or a speedup.

## The mismatch

The pinned MTPLX forge leaves `mtp.pre_fc_norm_embedding.weight` and `mtp.pre_fc_norm_hidden.weight` zero-centered in its sidecar. Its loader forms direct RMSNorm gamma as `(raw.float32 + 1).astype(raw.dtype)` for these two vectors. Other relevant norms in the optimized checkpoint are already direct gamma.

The pinned oMLX Qwen4 compatibility loader recognizes the trunk's direct-gamma convention, then subtracts one from every matching RMSNorm tensor. Its runtime adds one back. For the two exceptional vectors, this leaves the raw mostly negative vector as effective gamma rather than MTPLX's BF16-rounded `1 + raw`. The loader can succeed while its verifier rejects all drafts.

The read-only audit found the mismatch across all 12,800 elements of these vectors. Existing smoke logs contain zero accepted drafts in every segment; that zero numerator is not explained by the legacy last-summary-per-UID parser. Segment denominators count examined positions rather than every deeper proposed token.

## The isolated change

`scripts/prepare_mtp_norm_overlay.py` pins the original native package's four relevant source files, repaired config, MTP safetensors header and both tiny norm payload fingerprints. It copies the oMLX package to a new overlay and creates wrappers for the existing native Python/CLI. Dependencies and native binaries are reused. A separate config view keeps the six quantization overrides and links the unchanged tensor files.

The new view explicitly declares exactly the two exceptional keys under `text_config.mtp.omlx_zero_centered_norm_keys`. Only marked vectors receive MTPLX's BF16-rounded `+1` before the existing oMLX canonicalizer. Unmarked models and the AR control retain the original normalization policy. This is a checkpoint-specific overlay, not an inferred convention for arbitrary checkpoints.

Preparation refuses stale inputs and existing/overlapping destinations. Its manifest records original/copied runtime hashes, wrappers, config and linked-file identities. `verify_overlay` checks those records before use; it does not read/hash all model weights. Keep this manifest local because it includes machine paths.

## Validation gates

The notebook stage `mtp-norm-diagnostic` runs synthetic AR/MTP controls at concurrency 1/2/4 using the same view. C1 must pass objective checks and show both positive acceptance counters and actual draft emits before MTP C2/C4 proceeds. It uses 256-token performance probes and retains every disjoint stats segment. DEBUG logs expose existing per-cycle `rows`, `depth` and per-row acceptance observations; batch activation alone is insufficient evidence of simultaneous accepted MTP work.

Long-prefix agent-envelope pilots follow before a full performance matrix. Diagnostic DEBUG logging is disabled for the primary measurements. Restore services through the existing receipts on success and failure. Changed runtime/config/prompt inputs require fresh run IDs and matching controls.

Full `main`/`warm` collection with `omlx-mtp-native` also requires `BENCH_MTP_ACCEPTANCE_RUN` pointing to the successful diagnostic run. Its verified trial checkpoints, objective checks, C1 head acceptance/draft emits, restoration receipt and exact overlay approval are checked and pinned. The native runtime/model directory must match the manifest for both MTP and its paired AR control. Ordinary standalone native AR remains supported.
