"""Build the prefill and decode prompts once, measured with the Qwen4 tokenizer. Writes to private/v2/.

Run it once, from the qwen4/ folder, before any test::

    ~/.local/share/llm-serving-trial/omlx-085/venv/bin/python -I bench/build_inputs.py

It needs ``transformers`` and ``xgrammar`` (the omlx-085 environment has both; the rc1 one lacks
xgrammar) and the oMLX 0.8.5 source tree on this Mac. It prints each prompt's token count and takes a few
seconds. Running it again gives the same files.

Its outputs are prompts, so they go in ``private/`` and are never committed. The agent-shaped jobs are not
built here: they are ``private/jobs.json`` and ``private/jobs-hermes.json`` from ``capture/make_jobs.py``,
used unchanged.

Outputs
-------
prefill.json
    One prompt per size: 8K, 25K, 50K and 100K tokens, counted with the chat template. Each is a short
    generic system prompt, then "the user" pasting the fill text in parts of about 1,500 characters, each
    answered with a short fixed acknowledgement, then a final one-sentence question.

    There are no tools. An agent's system prompt and tools alone are 14-21K tokens, so they can't make an
    8K prompt, and prefill time depends on the token count, not on what the tokens are. The agent-shaped
    test covers the real envelopes.

    The same prompts are reused for every request. ``workloads`` makes each request cold at send time by
    putting a unique tag at the very start of the system prompt.

decode.json
    12 short prompts of 1.0-1.5K tokens with no tools. Each is a different stretch of the fill text plus a
    question asking for a long answer, so decode requests sent together share no prefix.

Fill text
---------
In a fixed order: the public oMLX docs that ``capture/make_jobs.py`` uses, then oMLX's own Python source
(Apache-2.0). The docs alone are about 59K tokens, too few for a 100K prompt. Prefill prompts take the
first parts; decode prompts take the parts after those.
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
"""The qwen4/ folder."""
PRIVATE = HERE / "private"
OUT = PRIVATE / "v2"
"""Where the prompt files are written."""
TRIAL = Path.home() / ".local/share/llm-serving-trial"
TOKENIZER = TRIAL / "omlx-085/models/Qwen4-35B-A3B-oQ4e-mtp"
"""The model folder whose tokenizer and chat template count the tokens."""
SRC = TRIAL / "omlx-085/src"
"""The oMLX 0.8.5 source tree the fill text comes from: a fixed snapshot (sha256 in omlx-085/omlx-source.sha256)."""

DOC_FILES = [
    "docs/TESTING.md",
    "docs/experimental/MoE_Expert_Offload.md",
    "README.md",
    "docs/experimental/qwen35_ane_prefill.md",
    "docs/experimental/distributed-cluster.md",
    "docs/experimental/prefill-accelerator.md",
    "docs/oQ_Quantization.md",
    "docs/Splash.md",
    "docs/admin-api.md",
    "docs/CONTRIBUTING.md",
    "docs/usage-analytics.md",
    "docs/web-ui-design.md",
    "docs/experimental/dflash_mlx_integration.md",
    "docs/affine4.md",
    "docs/affine8.md",
    "docs/custom-kernels.md",
]
"""The docs used first, in order: the same list and order as capture/make_jobs.py."""
CODE_FILES = [
    "omlx/scheduler.py",
    "omlx/engine_pool.py",
    "omlx/server.py",
    "omlx/settings.py",
    "omlx/oq.py",
    "omlx/model_settings.py",
]
"""The source files used after the docs, largest first: the most text from the fewest files."""
SIZES = [8_000, 25_000, 50_000, 100_000]
"""The prefill prompt sizes in tokens. Each prompt is the shortest one that reaches its size."""
DECODE_PROMPTS = 12
"""How many decode prompts: enough that a cell's 4 requests never share one."""
DECODE_TARGET = 1_000
"""The smallest size of a decode prompt, in tokens."""
TIMESTAMP = "[Fri 2026-12-04 15:43 EST] "
"""A fixed timestamp, written like the agents' own, so the prompts never change between builds."""
PREFILL_QUESTION = TIMESTAMP + "Summarize the material above in one sentence."
"""The prefill prompts' last message. Its answer doesn't matter: prefill requests stop after one token."""
SYSTEM = "You are a helpful assistant. Answer using the material the user provides."
"""The prefill prompts' system prompt."""
DECODE_QUESTION = (
    "Explain the material above to a new engineer joining the project, as a structured tutorial with "
    "sections, worked examples and a short glossary. Be thorough, at least 700 words."
)
"""The decode prompts' question: it asks for a reply long enough to reach the 1024-token cap."""


def fill_parts():
    """Yield the fill text as parts of about 1,500 characters, always in the same order.

    Docs are split at blank lines (paragraphs), and code before unindented lines (top-level definitions).
    Pieces are joined until a part reaches 1,500 characters. A part that runs long is cut at the last line
    break before 1,500 characters, or at exactly 1,500 if there's no line break past character 500: one
    source file has a very long line that would otherwise make a 148K-token part.

    Yields:
        ``(file, text)``: the source file's path within the oMLX tree, and the part's text.

    Raises:
        RuntimeError: If all the files are used up.
    """
    buf = ""
    for f in DOC_FILES + CODE_FILES:
        text = (SRC / f).read_text(errors="replace")
        sep = r"\n\s*\n" if f.endswith(".md") else r"\n(?=\S)"
        for piece in re.split(sep, text):
            buf += piece.rstrip() + ("\n\n" if f.endswith(".md") else "\n")
            while len(buf) >= 1500:
                cut = buf.rfind("\n", 0, 1500)
                cut = cut if cut > 500 else 1500
                yield f, buf[:cut].strip("\n")
                buf = buf[cut:]
    raise RuntimeError("fill text ran out")


def main():
    """Build both prompt files and write them to ``OUT``, printing each prompt's token count.

    Prefill: one history grows part by part; each size's prompt is the history at the first point where the
    whole prompt reaches that size, so the 8K prompt is the start of the 25K one, and so on. Decode: each
    prompt takes fresh parts, after those the prefill prompts used, until it reaches ``DECODE_TARGET``.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), trust_remote_code=True)
    system = [{"role": "system", "content": SYSTEM}]

    def count(messages):
        """Tokens in the prompt as the model sees it: the chat template applied, ready for its reply."""
        return len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    # ---- prefill: one growing history; each size is the shortest prefix of it that reaches its target
    final = [{"role": "user", "content": PREFILL_QUESTION}]
    parts, history, prompts = fill_parts(), [], []
    for target in SIZES:
        while count(system + history + final) < target:
            f, text = next(parts)
            n = len(history) // 2 + 1
            history += [
                {"role": "user", "content": f"Part {n} of the material I'm reading ({f}):\n\n{text}"},
                {"role": "assistant", "content": f"Got part {n}. I'll keep it in mind for your question."},
            ]
        msgs = system + history + final
        prompts.append({"size": f"{target // 1000}K", "target": target, "prompt_tokens": count(msgs), "messages": msgs})
        print(f"prefill {target // 1000:>3}K: {prompts[-1]['prompt_tokens']} tokens, {len(history) // 2} parts")

    # ---- decode: fresh parts (after those the prefill used), ~1K tokens each, no tools
    decode = []
    for i in range(DECODE_PROMPTS):
        body = ""
        while True:
            f, text = next(parts)
            body += text + "\n\n"
            msgs = [{"role": "user", "content": f"Here is some material ({f}):\n\n{body}{DECODE_QUESTION}"}]
            if count(msgs) >= DECODE_TARGET:
                break
        decode.append({"id": f"d{i + 1:02d}", "prompt_tokens": count(msgs), "messages": msgs})
    print("decode: " + ", ".join(str(d["prompt_tokens"]) for d in decode) + " tokens")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prefill.json").write_text(json.dumps({"prompts": prompts}, ensure_ascii=False))
    (OUT / "decode.json").write_text(json.dumps({"prompts": decode}, ensure_ascii=False))
    print(f"wrote {OUT / 'prefill.json'} and {OUT / 'decode.json'}")


if __name__ == "__main__":
    main()
