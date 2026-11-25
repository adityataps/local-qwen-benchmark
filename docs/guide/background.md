# Background

The ideas and side quests behind the results. The early material (trial #0 and the checkpoint work) comes from the author's private research notes. The rest is in the [result READMEs](../../results/README.md), the [methodology](../methodology.md) and the [MTP norm overlay notes](../mtp-norm-overlay.md).

## Batching vs speculative decoding

Both make a server faster, but in different directions.

- **Continuous batching** works *across* conversations. The server keeps each request's prompt, tokens and cache separate, but runs their model steps together. A second conversation can join while the first is still generating. oMLX does this.
- **Speculative decoding with MTP** works *within* one conversation. A small multi-token-prediction head built into the model guesses the next few tokens, and the main model checks all of them in one step. Correct guesses are kept, so several tokens can land per step. MTPLX does this with the model's own MTP head at depth 3, meaning up to three drafted tokens.

They aren't mutually exclusive: oMLX MTP does both. Neither should change answers. Batching keeps each conversation's computation separate, and exact speculative decoding only keeps drafts the main model agrees with. That fits the result that answer quality showed no detectable difference ([Findings](findings.md#5-answer-quality-no-detectable-difference)).

## Prefill vs decode

Every request has two phases. The standard explanation, from how LLM inference generally behaves rather than from profiling these runs, is that they hit different limits of the hardware.

- **Prefill** reads the whole prompt: here a 17–20K-token agent envelope. All those tokens go through the model in large matrix multiplications, so the GPU's arithmetic is the bottleneck (**compute-bound**). Running two prefills at once doesn't make either finish sooner, because the GPU is already full, and interleaving them adds overhead.
- **Decode** generates the reply one token per step. Each step has to stream the model's active weights from memory but does little arithmetic with them, so memory bandwidth is the bottleneck (**bandwidth-bound**). The arithmetic units sit partly idle. Batching fills them with other conversations' tokens, so one weight read serves several rows. Speculation fills them with draft tokens to verify.

That is the likely explanation for the reversal. The runs show the outcomes below, which fit it, but the runs didn't measure compute or bandwidth use directly:

- **Cold**, roughly 69–76% of the time is prefill ([How to read the numbers](README.md#how-to-read-the-numbers)). Batching made oMLX slower: oMLX AR drops from 15.01 tok/s at C1 to 12.60 at C4.
- **Warm**, the cached prefix removes most prefill and decode dominates. Batching pays off: oMLX AR rises from 44.64 tok/s at C1 to 93.43 at C4.
- Why MTP adds nothing on top of four-way batching is not explained by these runs. Under batching, oMLX attempted far fewer drafts, though it accepted them at about the same rate ([Findings](findings.md#3-mtp-helps-one-conversation-but-doesnt-stack-on-batching)).

## Why Ollama took turns

The agents originally shared Ollama 0.40.16 with its MLX runner. The running process already had `OLLAMA_NUM_PARALLEL=2` set, but that didn't help. In that version the MLX pipeline used a fixed generation slot and explicitly serialized requests, so no setting could add batching. This is specific to that version and backend, not a claim about every Ollama setup.

A probe sent two 256-token requests at almost the same instant:

| Request | First token after submission (s) | Last token after submission (s) |
|---|---:|---:|
| Native Ollama API | 20.64 | 25.05 |
| OpenAI-compatible API | 25.33 | 30.07 |

The second reply started only after the first ended, so there was **zero overlap**. Ollama accepted both requests. It just queued the second. Existing background work contributed to the 20–25 s waits, so these are queue observations, not clean standalone latency.

### The short-prompt probe (#0)

The first comparison of oMLX and MTPLX used short prompts, 256-token replies and two requests launched together. At that point oMLX had MTP off and no native kernels.

| Configuration | Single-stream decode (tok/s) | Pair finished (s) | Overlap (s) |
|---|---:|---:|---:|
| oMLX, MTP off (concurrency limit 2) | 49.59 | 7.515 | 6.721 |
| MTPLX, MTP depth 3 (serial) | 79.13 | 6.463 | 0 |

oMLX genuinely overlapped the two replies. It finished the pair in 7.515 s versus 11.098 s when it ran them back to back. MTPLX's faster serial decoding still finished first. MTPLX was less responsive for the second request, though: its content began at 3.561 s, versus 0.762 s on oMLX. This was a small test with short prompts. The long-envelope pairs in #4 tell a different story ([Findings](findings.md#4-pairs-long-prompts-erase-the-overlap)).

## Making the checkpoint load in oMLX

oMLX and MTPLX use the same checkpoint, `Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed` at revision `34ae535f2c817737a9c73c364fd6f20629f9a8f7`, which is about a 115 GB download. It was packaged for MTPLX, and oMLX tripped over two format differences.

- **The n-gram table looked like resident memory.** MTPLX stores a roughly 32 GB n-gram table as packed arrays in a separate file. oMLX's memory estimator didn't recognize it as something it could offload to SSD, so it priced the model at 112.49 GiB resident, above the memory ceiling, and refused to load it. A compatibility view fixed this. It reuses the original files through symlinks and exposes the table as 128 named shards with the original byte ranges. After that oMLX estimated 81.20 GiB resident.
- **One parameter had a different name.** The pack calls a convolution weight `ple.conv_weight`; oMLX expects `ple.conv1d.weight`. The view renames it in a copied header.

Nothing was re-quantized, and payload SHA-256 hashes were verified unchanged. The view needed about 36 GB of extra disk for the rewritten files.

## Getting MTP working in oMLX

This took two repairs, and the second one is the interesting one.

1. **Shape mismatch (#3).** With MTP on, oMLX failed to load the MTP head. It expected an index-projection weight of shape (640, 320) and found (640, 640). An audit of the head's 13 packed modules showed 6 stored as 8-bit (group size 64) and 7 as 4-bit (group size 32). The config only declared the 4-bit default, so oMLX built the 8-bit modules with the wrong shape. Six quantization overrides in a separate config view fixed loading, and every strict check passed. But the head accepted **zero** drafts: it drafted 69 tokens at C1, and the verifier rejected all of them ([table](results.md#metadata-repair-3-loads-zero-accepted)).
2. **Norm convention (#3b).** Two small MTP input norms, `mtp.pre_fc_norm_embedding.weight` and `mtp.pre_fc_norm_hidden.weight`, are stored *zero-centered*. MTPLX adds 1 when loading them, with BF16 rounding. oMLX assumed they followed the same direct convention as the rest of the model's norms. Its usual subtract-one-then-add-one handling cancelled out, leaving the raw, mostly negative values as the effective weights. That broke the head's predictions: across all 12,800 elements of the two vectors the values disagreed with MTPLX's. An overlay that marks exactly those two vectors fixed it, with no tensor files changed. Accepted head tokens went from 0 to 319 at C1, 278 at C2 and 268 at C4, and drafts were accepted while requests were batched ([table](results.md#norm-fix-3b-drafts-accepted)).

The lesson for the post: a model can load cleanly, answer correctly and still get no speculative speedup. Only the acceptance counters reveal it.

## Keeping cold runs cold

A fair cold comparison needs every engine to process the full prompt every time, with identical bytes. Two flaws had to be fixed.

1. **Dropped tool schemas and a cache leak (found before #1).** A first diagnostic pass sent chat requests with `tool_choice="none"`. oMLX responded by leaving out the tool schemas entirely, so Hermes's prompt was about 8,350 tokens on oMLX versus 17,270 on MTPLX. Ollama also reused thousands of prefix tokens despite distinct tasks. Those diagnostic timings were set aside. The corrected run, #1, renders the full prompt (system prompt, tool schemas and task) once with a shared template. Each engine then gets those exact bytes through its raw completions endpoint, and the reported token counts must match. #1's calibration showed exactly 16,692 Hermes and 20,018 OpenClaw tokens on all four configurations. Even so, Ollama reused thousands of prefix tokens in #1's first full throughput condition. The cache guard rejected it and stopped the run, which is why #1 is invalid.
2. **Identifier in the wrong place (fixed for #4).** This was the second isolation defect. Before the main run, a full 16-job, four-client Ollama cold-cache pilot gated the fix. On top of disabling caches, each cold request carries a small unique identifier so no engine can reuse a cached prefix. But the template writes the tool schemas *before* the system-message text. The identifier, placed in the message, therefore came after thousands of tokens that every request shared. The final study inserts a two-word identifier right after the system header, ahead of the tools. An audit bounds the shared leading tokens at four. The prompt bytes changed as a result, which is why the Nov 23 kernel study can't be pooled with #4 and #5.

## Getting the real agents to run

The restricted agent check limits each CLI to a single file-reading tool. The first attempt (#4) failed because OpenClaw 2026.11.5 automatically enables Tool Search when it isn't configured, adding three extra tool schemas, and its read policy implicitly grants `skills_read`. The rerun (#5) used run-only overrides to turn Tool Search off and deny `skills_read`. Production configuration files were not edited. Both agents then completed their tool round trip ([table](results.md#rerun-5-passed)).
