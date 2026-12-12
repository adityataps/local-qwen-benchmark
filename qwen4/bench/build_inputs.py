"""Build the v2 prefill and decode prompts once, measured with the Qwen4 tokenizer. Writes to private/v2/.

  ~/.local/share/llm-serving-trial/omlx-085/venv/bin/python -I bench/build_inputs.py      (from qwen4/)

Needs `transformers` and `xgrammar` (the omlx-085 venv has both) and reads files that stay on this Mac. Its outputs are prompts,
so they live in private/ and are never committed. The agent-shaped jobs are not built here: they are
private/jobs.json and private/jobs-hermes.json, from capture/make_jobs.py, used unchanged.

prefill.json  one prompt per size (8K, 25K, 50K, 100K tokens, measured with the chat template): a short
              generic system prompt, then the fill text pasted in by "the user" in ~1,500-character parts with
              short fixed acknowledgements, then a final question. No tools: an agent envelope alone is 14-21K
              tokens, so it can't make an 8K prompt, and the agent-shaped test covers the real envelopes. Each
              request is made cold at send time (bench/workloads.py puts a unique tag at the very start of the
              system prompt), so the same prompt can be reused.
decode.json   12 short prompts (1.0-1.5K tokens, no tools), each a different part of the fill text plus a question
              asking for a long answer, so concurrent decode requests share no prefix.

Fill text, in a fixed order: the same public oMLX docs as capture/make_jobs.py, then oMLX's own Python source
(Apache-2.0). The docs alone are ~59K tokens, too few for 100K prompts.
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
PRIVATE = HERE / "private"
OUT = PRIVATE / "v2"
TRIAL = Path.home() / ".local/share/llm-serving-trial"
TOKENIZER = TRIAL / "omlx-085/models/Qwen4-35B-A3B-oQ4e-mtp"
SRC = TRIAL / "omlx-085/src"  # oMLX 0.8.5 source tree: a fixed snapshot (sha256 in omlx-085/omlx-source.sha256)

DOC_FILES = [  # the same list and order as capture/make_jobs.py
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
CODE_FILES = [  # then source files, largest first gives the most text for the fewest files
    "omlx/scheduler.py",
    "omlx/engine_pool.py",
    "omlx/server.py",
    "omlx/settings.py",
    "omlx/oq.py",
    "omlx/model_settings.py",
]
SIZES = [8_000, 25_000, 50_000, 100_000]
DECODE_PROMPTS = 12
DECODE_TARGET = 1_000
TIMESTAMP = "[Fri 2026-12-04 15:43 EST] "
PREFILL_QUESTION = TIMESTAMP + "Summarize the material above in one sentence."
SYSTEM = "You are a helpful assistant. Answer using the material the user provides."
DECODE_QUESTION = (
    "Explain the material above to a new engineer joining the project, as a structured tutorial with "
    "sections, worked examples and a short glossary. Be thorough, at least 700 words."
)


def fill_parts():
    """Yield (source file, ~1,500-character part) in a fixed order: docs paragraphs, then code blocks."""
    buf = ""
    for f in DOC_FILES + CODE_FILES:
        text = (SRC / f).read_text(errors="replace")
        sep = r"\n\s*\n" if f.endswith(".md") else r"\n(?=\S)"  # code: split before unindented lines
        for piece in re.split(sep, text):
            buf += piece.rstrip() + ("\n\n" if f.endswith(".md") else "\n")
            while len(buf) >= 1500:  # a long piece (e.g. a big literal in code) is cut into 1,500-char slices
                cut = buf.rfind("\n", 0, 1500)
                cut = cut if cut > 500 else 1500
                yield f, buf[:cut].strip("\n")
                buf = buf[cut:]
    raise RuntimeError("fill text ran out")


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), trust_remote_code=True)
    system = [{"role": "system", "content": SYSTEM}]

    def count(messages):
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
