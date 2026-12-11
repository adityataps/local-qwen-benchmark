"""Phase 2, step 2: build the fixed job list.

12 jobs = 4 sessions x 3 questions.
  sessions s1, s2: ~25K prompt tokens (interactive p10, early in a conversation)
  sessions s3, s4: ~40K prompt tokens (interactive p50-p90, long conversation)

Each prompt = OpenClaw's real captured envelope (system prompt + 12 tools, ~21.3K tokens)
            + synthetic conversation history (public oMLX docs pasted in by "the user",
              with short fixed assistant acknowledgements)
            + a final user question that asks for a long, tool-free answer
            + OpenClaw's runtime-context user message (as captured).

The 3 questions of a session share everything up to the final question, so in warm
cells the session prefix is cached and only the last ~250 tokens are new. Sizes are
measured with the Qwen4 tokenizer (rendered chat template incl. tools).

Output: private/jobs.json

--harness hermes builds the Hermes variant instead (private/jobs-hermes.json):
  sessions s1, s2: ~46K and s3, s4: ~54K prompt tokens (Hermes interactive p10-p90 is 46-53K)
  envelope: Hermes's real Discord system prompt + 19 tools (capture_hermes.py, ~14K tokens)
  history: tool-call turns, as in real Hermes sessions (91% of its calls end in a tool call):
           the assistant calls read_file and the tool result is a doc chunk
  no runtime-context message (Hermes doesn't send one); the question is the last message.
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
PRIVATE = HERE / "private"
TOKENIZER = Path.home() / ".local/share/llm-serving-trial/omlx-085/models/Qwen4-35B-A3B-oQ4e-mtp"
DOCS = Path.home() / ".local/share/llm-serving-trial/omlx-085/src"
DOC_FILES = [  # public, English, varied technical prose; fixed order = deterministic jobs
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
SESSIONS = [("s1", 25_000), ("s2", 25_000), ("s3", 40_000), ("s4", 40_000)]
QUESTIONS = [
    "Using the documentation I pasted above, write a detailed step-by-step operator runbook for running "
    "this in my homelab: prerequisites, configuration, verification, common failure modes and rollback.",
    "Write a critical technical review of the design described in the material above: strengths, "
    "weaknesses, operational risks, and what you would test first and why.",
    "Explain the material above to a new engineer joining the project, as a structured tutorial with "
    "sections, worked examples and a short glossary.",
]
ANSWER_RULES = " Be thorough, at least 700 words. Answer directly in this message; do not call any tools."
TIMESTAMP = "[Fri 2026-12-04 15:43 EST] "


def chunks():
    """Yield ~1,500-character paragraph-aligned chunks from the docs, in a fixed order."""
    buf = ""
    for f in DOC_FILES:
        text = (DOCS / f).read_text(errors="replace")
        for para in re.split(r"\n\s*\n", text):
            buf += para.strip() + "\n\n"
            if len(buf) >= 1500:
                yield f, buf.strip()
                buf = ""


HERMES_SESSIONS = [("s1", 46_000), ("s2", 46_000), ("s3", 54_000), ("s4", 54_000)]


def hermes_chunks():
    """Like chunks(), but over every public doc and Python source file in the oMLX tree (sorted), since
    the Hermes sessions need ~3x the text. Returns the file path too, as the read_file argument."""
    files = sorted(
        p
        for p in DOCS.rglob("*")
        if p.suffix in (".md", ".py") and p.is_file() and ".git" not in p.parts and "tests" not in p.parts
    )
    buf = ""
    for f in files:
        for para in re.split(r"\n\s*\n", f.read_text(errors="replace")):
            buf += para.strip() + "\n\n"
            if len(buf) >= 4000:
                yield str(f.relative_to(DOCS)), buf.strip()
                buf = ""


def main_hermes(tok):
    env = json.loads((PRIVATE / "hermes-envelope-discord.json").read_text())
    system, tools = env["messages"], env["tools"]
    assert any(t["function"]["name"] == "read_file" for t in tools)

    def count(messages):
        return len(tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True))

    source = hermes_chunks()
    jobs, sessions = [], {}
    for sid, target in HERMES_SESSIONS:
        opener = [
            {
                "role": "user",
                "content": "I'm going to have you read through the oMLX source tree and docs, "
                "then I'll ask you questions about it. Read files one at a time.",
            }
        ]
        history, n = list(opener), 0
        while True:
            longest = system + history + [{"role": "user", "content": QUESTIONS[0] + ANSWER_RULES}]
            if count(longest) >= target - 900:
                break
            f, text = next(source)
            n += 1
            call_id = f"call_{sid}_{n:03d}"
            history += [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": f})},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call_id, "content": text},
            ]
        sessions[sid] = {"target": target, "tool_turns": n, "prefix_tokens": count(system + history)}
        for qi, q in enumerate(QUESTIONS, 1):
            q = q.replace("documentation I pasted above", "files you read above").replace(
                "material above", "files you read above"
            )
            msgs = system + history + [{"role": "user", "content": q + ANSWER_RULES}]
            jobs.append(
                {
                    "id": f"{sid}q{qi}",
                    "session": sid,
                    "size": f"{target // 1000}K",
                    "prompt_tokens": count(msgs),
                    "prefix_messages": len(system) + len(history),
                    "messages": msgs,
                }
            )
    jobs.sort(key=lambda j: (j["id"][-1], j["session"]))
    out = {"harness": "hermes", "tools": tools, "sessions": sessions, "jobs": jobs}
    (PRIVATE / "jobs-hermes.json").write_text(json.dumps(out, ensure_ascii=False))
    print("envelope tokens:", count(system), "| system", len(system[0]["content"]), "chars,", len(tools), "tools")
    for sid, x in sessions.items():
        print(sid, x)
    for j in jobs:
        print(j["id"], j["size"], "prompt tokens", j["prompt_tokens"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", choices=["openclaw", "hermes"], default="openclaw")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), trust_remote_code=True)
    if a.harness == "hermes":
        return main_hermes(tok)
    wire = json.loads((PRIVATE / "openclaw-wire-default.json").read_text())
    system = [m for m in wire["messages"] if m["role"] == "system"]
    runtime_ctx = wire["messages"][-1]  # "OpenClaw runtime context: ..." user message
    assert runtime_ctx["role"] == "user" and runtime_ctx["content"].startswith("OpenClaw runtime context")
    tools = wire["tools"]

    def count(messages):
        return len(tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True))

    source = chunks()
    jobs, sessions = [], {}
    for sid, target in SESSIONS:
        history, n = [], 0
        while True:  # add pasted-doc turns until the longest question lands at the target size
            longest = (
                system + history + [{"role": "user", "content": TIMESTAMP + QUESTIONS[0] + ANSWER_RULES}, runtime_ctx]
            )
            if count(longest) >= target - 600:
                break
            f, text = next(source)
            n += 1
            history += [
                {"role": "user", "content": f"Part {n} of the docs I'm reading ({f}):\n\n{text}"},
                {"role": "assistant", "content": f"Got part {n}. I'll keep it in mind for your question."},
            ]
        sessions[sid] = {"target": target, "history_turns": n, "prefix_tokens": count(system + history)}
        for qi, q in enumerate(QUESTIONS, 1):
            msgs = system + history + [{"role": "user", "content": TIMESTAMP + q + ANSWER_RULES}, runtime_ctx]
            jobs.append(
                {
                    "id": f"{sid}q{qi}",
                    "session": sid,
                    "size": f"{target // 1000}K",
                    "prompt_tokens": count(msgs),
                    "prefix_messages": len(system) + len(history),
                    "messages": msgs,
                }
            )

    # interleave so concurrent requests come from different sessions: s1q1 s2q1 s3q1 s4q1 s1q2 ...
    jobs.sort(key=lambda j: (j["id"][-1], j["session"]))
    out = {"tools": tools, "sessions": sessions, "jobs": jobs}
    (PRIVATE / "jobs.json").write_text(json.dumps(out, ensure_ascii=False))
    for sid, s in sessions.items():
        print(sid, s)
    for j in jobs:
        print(j["id"], j["size"], "prompt tokens", j["prompt_tokens"])


if __name__ == "__main__":
    main()
