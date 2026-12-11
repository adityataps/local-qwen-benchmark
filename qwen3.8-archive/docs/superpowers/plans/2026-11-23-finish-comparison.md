# Finish the local Qwen comparison

Approved in conversation: “Let's complete the remaining tasks.” This executes the remaining-tests note in the Obsidian Qwen post folder and the original benchmark spec, with fresh run IDs for changed inputs.

## Constraints and rulings

- One inference engine at a time on the Mac Studio, using the existing host lock and receipt-backed service isolation/restoration. No production model, agent configuration, or original runtime edits.
- Preserve frozen private agent envelopes and synthetic tasks. Judge only screened synthetic task/reference/answer data, with the existing $4 ceiling and no automatic funding.
- Root-cause investigation found the shared template emits tools before system content. Move the cache-isolation identifier ahead of the tools in the final rendered system message, and verify token-level shared-prefix bounds before timing. The final comparison needs a fresh native-oMLX control because prompt bytes change.
- Investigate oMLX MTP in a separate runtime overlay and explicit model-view convention; require genuine acceptance and correctness before a full MTP matrix. Keep unsuccessful experiments and exclusions visible.
- Preserve original experiment data and published kernel comparison. No resume after changing frozen inputs. No automatic alternate-checkpoint download.

## Tasks

1. Reproduce/fix post-template cold-prefix isolation with a regression fixture and actual tokenizer audit. Pilot full 16-job Ollama C4 workload, plus fresh native oMLX/MTPLX controls. Gate timing on prompt counts and cache evidence.
2. Investigate MTP norm conventions versus the producer/working MTPLX implementation. Verify a numeric fixture, then run bounded C1/C2/C4 synthetic acceptance/correctness probes using an isolated overlay. Document batching/fallback evidence.
3. Execute the notebook-controlled repeated cold matrix for native oMLX AR, MTPLX AR, serial MTPLX MTP depth 3 and installed Ollama default speculation. Three repetitions at C1/2/4, five matched singleton/pair baselines, separate warm replay, quality C1/C4. Add oMLX MTP only after acceptance validates; otherwise report its measured limitation.
4. Complete blinded Claude grading after timing. Analyze speed/throughput/TTFT, correctness, counters and telemetry; execute the results notebook. Run bounded actual-agent mixed/tool checks when configuration permits, documenting deployment semantics separately.
5. Review, verify restoration, export numeric-only evidence to the private repo, update Obsidian draft/research/results/remaining tests, integrate and push main under the existing authorization. Keep raw private records ignored and the vault local-only.

## Verification and review focus

Run unit tests for changed behavior and the complete suite. Verify actual token counts, short prefix bounds, no long-prefix reuse, checkpoint hashes, successful transport/generation, actual output lengths and truncation, sampled memory/swap, and restoration config hashes. Request one fresh review before final integration. Never interpret drafting alone as acceptance, workload-level counters as simultaneous MTP decoding, or different-weight Ollama results as an identical-weights ablation. Optional C8 and larger quality suites require a concrete need; they are not completion gates.
