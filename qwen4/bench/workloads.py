"""Workloads: the cells of each test, and the exact requests each cell sends (design doc, section 3).

A cell is one measured setting within a phase, such as "25K-token prompt, 2 requests at once". This module
lists the cells (``cells``) and builds each cell's requests (``batches`` or ``conversations``). It sends
nothing; ``drive`` does that.

A cell's requests depend only on the repetition and the cell, never on the runtime. So every runtime gets
byte-identical prompts, seeds and headers, and the only thing that differs between runtimes is the runtime.

The three phases
----------------
    prefill  How fast a runtime reads a long prompt. Prompt sizes 8K / 25K / 50K / 100K tokens, at
             concurrency 1, 2 and 4. Thinking off, max_tokens 1, cold cache. 12 cells.
    decode   How fast it writes. Short prompts (~1K tokens), replies of up to 1024 tokens, at concurrency
             1, 2 and 4, with thinking high and off. 6 cells.
    agent    Real agent-shaped traffic: OpenClaw's and Hermes's system prompts and tools, long histories,
             at concurrency 1, 2 and 4, with thinking high and off. Warm cache. 12 cells.

How each phase sends
--------------------
prefill and decode send BATCHES. A batch is N requests sent together (N = the cell's concurrency); the
next batch starts only when all of them have finished. Each cell has 4 measured requests: 4 batches of 1,
2 batches of 2, or 1 batch of 4 (``ROUNDS``).

agent sends CONVERSATIONS. Each cell has 4 conversations (sessions s1 to s4) of 3 turns each. Up to N
conversations run at once, and each one sends its next turn only after the previous turn answered, as a
real agent would.

Cold and warm
-------------
A cold request can't reuse anything in the runtime's prompt cache. ``_cold`` makes one by putting a unique
tag at the very start of the system prompt, so the whole prompt is new to the runtime.

An agent turn is warm: its conversation's shared history is already cached, but the new turn isn't. Before
its turns, each conversation sends one unmeasured "prime" request with the shared history, which loads the
history into the cache.

Inputs
------
All in ``private/``, which is never committed:

    v2/prefill.json     the 4 prefill prompts, from bench/build_inputs.py
    v2/decode.json      the 12 decode prompts, from bench/build_inputs.py
    jobs.json           the OpenClaw-style agent jobs, from capture/make_jobs.py
    jobs-hermes.json    the Hermes-style agent jobs, from capture/make_jobs.py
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
"""The input file for each kind of workload. The tests point these at made-up files."""

CONCURRENCY = (1, 2, 4)
"""How many requests (prefill, decode) or conversations (agent) run at once."""

THINKING = ("high", "off")
"""The reasoning efforts tested. Production agents use medium or high; Qwen4 has no medium."""

SIZES = ("8K", "25K", "50K", "100K")
"""The prefill prompt sizes, as named in prefill.json."""

ENVELOPES = ("openclaw", "hermes")
"""The two agent envelopes (system prompt and tools)."""

MAX_TOKENS = 1024
"""The reply cap for decode and agent requests (design doc, section 3.1)."""

ROUNDS = {1: 4, 2: 2, 4: 1}
"""Batches per cell, by concurrency, so every prefill and decode cell has 4 measured requests."""

SESSION_HEADER = {"openclaw": "x-session-affinity", "hermes": "x-session-affinity"}
"""The session header each agent sends, or None for none.

Both agents send ``x-session-affinity`` with a per-session value, as production does (design doc, section
3C). OpenClaw sends it because its production model entry sets ``sendSessionAffinityHeaders: true``.
Hermes sends it since 2026-12-12, when ``session_affinity_header: x-session-affinity`` was added to its
``omlx-macstudio`` provider (the setting takes a header name and is off by default). oMLX ignores the
header; MTPLX uses it to keep each session's cache.
"""


@dataclass(frozen=True)
class Cell:
    """One measured setting within a phase.

    Attributes:
        phase: ``"prefill"``, ``"decode"`` or ``"agent"``.
        concurrency: Requests (prefill, decode) or conversations (agent) at once: 1, 2 or 4.
        thinking: ``"high"`` or ``"off"``. Always ``"off"`` for prefill.
        size: The prompt size for prefill cells, such as ``"25K"``; otherwise None.
        envelope: ``"openclaw"`` or ``"hermes"`` for agent cells; otherwise None.
    """

    phase: str
    concurrency: int
    thinking: str
    size: str | None = None
    envelope: str | None = None

    @property
    def name(self) -> str:
        """A short name, unique within its phase and safe for a folder name.

        For example ``8K-c2`` (prefill), ``c4-high`` (decode), ``openclaw-c1-off`` (agent).
        """
        if self.phase == "prefill":
            return f"{self.size}-c{self.concurrency}"
        if self.phase == "decode":
            return f"c{self.concurrency}-{self.thinking}"
        return f"{self.envelope}-c{self.concurrency}-{self.thinking}"


def cells(phase: str) -> list[Cell]:
    """List a phase's cells, in the order they run.

    Args:
        phase: ``"prefill"``, ``"decode"`` or ``"agent"``.

    Returns:
        12 prefill cells (each size at each concurrency), 6 decode cells (each thinking level at each
        concurrency) or 12 agent cells (each envelope, thinking level and concurrency).

    Raises:
        ValueError: For any other phase name.
    """
    if phase == "prefill":
        return [Cell("prefill", c, "off", size=s) for s in SIZES for c in CONCURRENCY]
    if phase == "decode":
        return [Cell("decode", c, t) for t in THINKING for c in CONCURRENCY]
    if phase == "agent":
        return [Cell("agent", c, t, envelope=e) for e in ENVELOPES for t in THINKING for c in CONCURRENCY]
    raise ValueError(phase)


@dataclass
class Conversation:
    """One agent session's requests, for ``drive.run_conversations``.

    Attributes:
        session: The session name, ``"s1"`` to ``"s4"``.
        prime: An unmeasured request that sends the session's shared history (with a one-token reply), so
            the runtime caches it before the measured turns.
        turns: The measured turns, in the order they must be sent.
    """

    session: str
    prime: Request
    turns: list[Request]


# ---------------------------------------------------------------- per-phase requests


def batches(cell: Cell, rep: int) -> list[list[Request]]:
    """Build a prefill or decode cell's requests, grouped in batches.

    Prefill: every request uses the cell's prompt size, made cold with its own tag; max_tokens 1, thinking
    off. Decode: each request uses a different decode prompt, so requests sent together share no prefix;
    max_tokens ``MAX_TOKENS``, the cell's thinking level.

    Args:
        cell: A prefill or decode cell.
        rep: The repetition number. It's part of every job id, so each repetition gets new tags and seeds.

    Returns:
        ``ROUNDS[cell.concurrency]`` batches of ``cell.concurrency`` requests each.

    Raises:
        ValueError: For an agent cell, which sends conversations instead.
    """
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
                p = prompts[k % len(prompts)]  # a different prompt for each request in the cell
                jid = f"r{rep}/decode/{cell.name}/b{b}.{i}/{p['id']}"
                batch.append(Request(jid, _cold(p["messages"], jid), max_tokens=MAX_TOKENS, thinking=cell.thinking))
                k += 1
            out.append(batch)
        return out
    raise ValueError(f"{cell.phase} cells send conversations, not batches")


def conversations(cell: Cell, rep: int) -> list[Conversation]:
    """Build an agent cell's conversations.

    Uses the envelope's existing jobs from ``capture/make_jobs.py`` unchanged, apart from one short tag. Each
    of the 4 sessions has a shared history and 3 different final questions (q1, q2, q3), which become its 3
    turns. The turns don't include earlier turns' answers; if they did, each runtime would see different
    prompts.

    Each turn's first new message starts with ``[turn <tag>]``. The shared history before it stays
    identical, so it's served from the cache, but the tag stops a later cell from reusing an earlier cell's
    identical full prompt, which would be almost entirely cached.

    Every request carries the envelope's session header (see ``SESSION_HEADER``), with one value per
    conversation; the prime uses the same value as its conversation's turns.

    Args:
        cell: An agent cell.
        rep: The repetition number.

    Returns:
        One Conversation per session, s1 to s4, each with its turns in order q1, q2, q3.

    Raises:
        ValueError: For a prefill or decode cell, which sends batches instead.
    """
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
        p = jobs[0]["prefix_messages"]  # how many messages make up the shared history
        prime_msgs = copy.deepcopy(jobs[0]["messages"][:p]) + [{"role": "user", "content": "Reply with OK."}]
        prime = Request(f"r{rep}/agent/{cell.name}/{session}/prime", prime_msgs, 1, "off", tools, dict(headers))
        turns = []
        for job in jobs:
            jid = f"r{rep}/agent/{cell.name}/{job['id']}"
            msgs = copy.deepcopy(job["messages"])
            msgs[p]["content"] = f"[turn {_tag(jid, 8)}] " + msgs[p]["content"]
            turns.append(Request(jid, msgs, MAX_TOKENS, cell.thinking, tools, dict(headers)))
        out.append(Conversation(session, prime, turns))
    return out


# ---------------------------------------------------------------- helpers


def _cold(messages: list[dict], job_id: str) -> list[dict]:
    """Return a copy of ``messages`` that no runtime can have cached.

    Puts ``[bench-nonce <tag>]`` at the very start of the system prompt (or adds a system message with just
    the tag). Prompt caches match from the first token, so nothing after the tag can be reused either. The
    tag comes from the job id, so every runtime gets the same tokens for the same request.
    """
    msgs = copy.deepcopy(messages)
    tag = f"[bench-nonce {_tag(job_id, 16)}]\n"
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = tag + msgs[0]["content"]
    else:
        msgs.insert(0, {"role": "system", "content": tag.strip()})
    return msgs


def _tag(s: str, n: int) -> str:
    """The first ``n`` hex digits of the SHA-256 of ``s``: a short tag that's stable across runs."""
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def _prompt_by_size(size: str) -> dict:
    """The prefill prompt of the given size, such as ``"25K"``. Raises KeyError if there's none."""
    for p in _load("prefill")["prompts"]:
        if p["size"] == size:
            return p
    raise KeyError(size)


@cache
def _load(name: str) -> dict:
    """Read and parse one input file (a key of ``INPUTS``). Each file is read once, then kept in memory."""
    return json.loads(INPUTS[name].read_text())


def check_inputs() -> list[str]:
    """Check that every input file exists and has the expected shape. Used by the dry run.

    Returns:
        A list of problems, one line each, or an empty list if everything is usable.
    """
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
