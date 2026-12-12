"""Workloads: the cells of each phase, and the exact requests each cell sends (design doc, section 3).

A cell is one measured setting within a phase. A cell's requests depend only on (repetition, cell), never on
the runtime, so every runtime gets byte-identical prompts, seeds and headers.

  prefill  sizes 8K/25K/50K/100K x concurrency 1/2/4, thinking off, max_tokens 1, cold cache
  decode   concurrency 1/2/4 x thinking high/off, max_tokens 1024
  agent    envelopes openclaw/hermes x concurrency 1/2/4 x thinking high/off, max_tokens 1024, warm cache

prefill and decode send BATCHES: N requests together, wait for all, then the next batch.
agent sends CONVERSATIONS: 4 sessions x 3 turns; up to N sessions at once, each sending its next turn only
after the previous one answered (bench/drive.py).

Inputs (private/, never committed): v2/prefill.json and v2/decode.json from bench/build_inputs.py, and
jobs.json / jobs-hermes.json from capture/make_jobs.py.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .client import Request

PRIVATE = Path(__file__).resolve().parents[1] / "private"
INPUTS = {
    "prefill": PRIVATE / "v2/prefill.json",
    "decode": PRIVATE / "v2/decode.json",
    "openclaw": PRIVATE / "jobs.json",
    "hermes": PRIVATE / "jobs-hermes.json",
}

CONCURRENCY = (1, 2, 4)
THINKING = ("high", "off")
SIZES = ("8K", "25K", "50K", "100K")
ENVELOPES = ("openclaw", "hermes")
MAX_TOKENS = 1024
# Batches per concurrency, so every prefill/decode cell has 4 measured requests: 4x1, 2x2, 1x4.
ROUNDS = {1: 4, 2: 2, 4: 1}
# Only OpenClaw sends a session header (its production model entry sets sendSessionAffinityHeaders: true);
# Hermes's session_affinity_header is opt-in and unset (design doc, section 3C).
SESSION_HEADER = {"openclaw": "x-session-affinity", "hermes": None}


@dataclass(frozen=True)
class Cell:
    phase: str  # prefill | decode | agent
    concurrency: int
    thinking: str
    size: str | None = None  # prefill
    envelope: str | None = None  # agent

    @property
    def name(self) -> str:
        """Folder-safe name, unique within a phase: 8K-c2, c4-high, openclaw-c1-off."""
        if self.phase == "prefill":
            return f"{self.size}-c{self.concurrency}"
        if self.phase == "decode":
            return f"c{self.concurrency}-{self.thinking}"
        return f"{self.envelope}-c{self.concurrency}-{self.thinking}"


def cells(phase: str) -> list[Cell]:
    if phase == "prefill":
        return [Cell("prefill", c, "off", size=s) for s in SIZES for c in CONCURRENCY]
    if phase == "decode":
        return [Cell("decode", c, t) for t in THINKING for c in CONCURRENCY]
    if phase == "agent":
        return [Cell("agent", c, t, envelope=e) for e in ENVELOPES for t in THINKING for c in CONCURRENCY]
    raise ValueError(phase)


@dataclass
class Conversation:
    session: str
    prime: Request  # unmeasured: caches the session's shared history before the measured turns
    turns: list[Request]


# ---------------------------------------------------------------- per-phase requests


def batches(cell: Cell, rep: int) -> list[list[Request]]:
    """prefill / decode: ROUNDS[c] batches of c requests."""
    if cell.phase == "prefill":
        prompt = _prompt_by_size(cell.size)
        out = []
        for b in range(ROUNDS[cell.concurrency]):
            batch = []
            for i in range(cell.concurrency):
                jid = f"r{rep}/prefill/{cell.name}/b{b}.{i}"
                batch.append(Request(jid, _cold(prompt["messages"], jid), max_tokens=1, thinking="off"))
            out.append(batch)
        return out
    if cell.phase == "decode":
        prompts = _load("decode")["prompts"]
        out, k = [], 0
        for b in range(ROUNDS[cell.concurrency]):
            batch = []
            for i in range(cell.concurrency):
                p = prompts[k % len(prompts)]  # distinct prompts within a cell: no shared prefix in a batch
                jid = f"r{rep}/decode/{cell.name}/b{b}.{i}/{p['id']}"
                batch.append(Request(jid, _cold(p["messages"], jid), max_tokens=MAX_TOKENS, thinking=cell.thinking))
                k += 1
            out.append(batch)
        return out
    raise ValueError(f"{cell.phase} cells send conversations, not batches")


def conversations(cell: Cell, rep: int) -> list[Conversation]:
    """agent: one Conversation per session (s1..s4), turns q1, q2, q3 in order."""
    if cell.phase != "agent":
        raise ValueError(f"{cell.phase} cells send batches, not conversations")
    data = _load(cell.envelope)
    tools = data["tools"]
    by_session: dict[str, list[dict]] = {}
    for job in sorted(data["jobs"], key=lambda j: j["id"]):  # s1q1, s1q2, s1q3, s2q1, ...
        by_session.setdefault(job["session"], []).append(job)
    hdr_name = SESSION_HEADER[cell.envelope]
    out = []
    for session, jobs in by_session.items():
        headers = {hdr_name: f"v2-r{rep}-{cell.name}-{session}"} if hdr_name else {}
        p = jobs[0]["prefix_messages"]
        prime_msgs = copy.deepcopy(jobs[0]["messages"][:p]) + [{"role": "user", "content": "Reply with OK."}]
        prime = Request(f"r{rep}/agent/{cell.name}/{session}/prime", prime_msgs, 1, "off", tools, dict(headers))
        turns = []
        for job in jobs:
            jid = f"r{rep}/agent/{cell.name}/{job['id']}"
            msgs = copy.deepcopy(job["messages"])
            # Warm = the shared history is cached, the new turn is not. The tag stops a later cell from
            # reusing an earlier cell's identical full prompt (an exact repeat would be ~100% cached).
            msgs[p]["content"] = f"[turn {_tag(jid, 8)}] " + msgs[p]["content"]
            turns.append(Request(jid, msgs, MAX_TOKENS, cell.thinking, tools, dict(headers)))
        out.append(Conversation(session, prime, turns))
    return out


# ---------------------------------------------------------------- helpers


def _cold(messages: list[dict], job_id: str) -> list[dict]:
    """A unique tag at the very start of the system prompt: nothing can match any cached prefix.
    Deterministic from the job id, so every runtime gets the same tokens."""
    msgs = copy.deepcopy(messages)
    tag = f"[bench-nonce {_tag(job_id, 16)}]\n"
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = tag + msgs[0]["content"]
    else:
        msgs.insert(0, {"role": "system", "content": tag.strip()})
    return msgs


def _tag(s: str, n: int) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def _prompt_by_size(size: str) -> dict:
    for p in _load("prefill")["prompts"]:
        if p["size"] == size:
            return p
    raise KeyError(size)


@cache
def _load(name: str) -> dict:
    return json.loads(INPUTS[name].read_text())


def check_inputs() -> list[str]:
    """For the dry run: problems with the input files, or [] if all are present and usable."""
    problems = []
    for name, path in INPUTS.items():
        if not path.exists():
            problems.append(f"missing {path}")
            continue
        try:
            d = _load(name)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{path}: {e}")
            continue
        if name == "prefill" and sorted(p["size"] for p in d["prompts"]) != sorted(SIZES):
            problems.append(f"{path}: sizes {[p['size'] for p in d['prompts']]}, expected {list(SIZES)}")
        if name in ENVELOPES and len(d["jobs"]) != 12:
            problems.append(f"{path}: {len(d['jobs'])} jobs, expected 12")
    return problems
