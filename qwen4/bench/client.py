"""Request engine: send one streaming chat request to a runtime and record everything about it.

Every measurement in the benchmark goes through ``send``. It takes a ``Runtime`` (where the server is) and
a ``Request`` (what to send), streams the answer, and returns a ``Result``. It never raises: a failure is
recorded on the Result, so one bad request can't stop a run.

Example
-------
::

    rt = Runtime("omlx", "http://127.0.0.1:8003", "Qwen4-35B-A3B-oQ4e-mtp")
    req = Request("demo/1", [{"role": "user", "content": "Hi"}], max_tokens=64, thinking="off")
    r = send(rt, req)
    r.ok               # True if the answer came back clean and complete
    r.timing()         # {"ttft_s": 0.21, "decode_tps": 71.3, ...}
    r.record()         # one JSON-able dict for requests.jsonl, without the reply text

Wire formats
------------
    "openai"  oMLX and MTPLX: POST {base}/v1/chat/completions, answered with server-sent events (SSE).
    "ollama"  Ollama: POST {base}/api/chat, answered with one JSON object per line. Ollama's native API is
              used because its OpenAI-compatible endpoint ignores top_k and min_p.

Fixed sampling
--------------
Every request to every runtime carries the same sampling settings (``SAMPLING``) and a seed taken from its
job id, so the runtimes are compared on equal terms (design doc, section 3.1). Each runtime accepts a
different set of field names; ``OPENAI_FIELDS`` and ``OLLAMA_OPTIONS`` map the settings onto them.

What a Result records
---------------------
- The send time, and the arrival time of every streamed chunk with its kind (reasoning, content or tool
  call) and its length in characters. One chunk can hold several tokens, because speculative decoding often
  sends a run of accepted tokens at once, so these are arrival times as seen on the wire, not per-token
  times.
- The token counts the runtime reports (prompt, cached, completion, reasoning) and the finish reason.
- Errors. Anything that isn't a clean, complete answer is an error, of one of these kinds:

    http       The server answered with an HTTP error status, for example MTPLX's 409 "session already in
               flight".
    stream     The stream reported an error itself: finish_reason "error", or an error object.
    truncated  The stream ended without its end marker ([DONE], or Ollama's ``done: true``).
    empty      No tokens came back, although max_tokens was more than 1.
    exception  The connection failed or timed out, or the stream couldn't be parsed.

  The Dec 11 harness counted a stream that ended with finish_reason "error" as a success. This module
  never does.

The reply text is kept on the Result so the caller can save it in ``runs/``, which is never committed.
This module never prints it. It uses only the Python standard library.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
"""Qwen4's published sampling defaults, sent explicitly on every request (design doc, section 3.1)."""

OPENAI_FIELDS = {
    "omlx": ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"),
    "mtplx": ("temperature", "top_p", "top_k", "presence_penalty"),
}
"""Which ``SAMPLING`` keys each OpenAI-style runtime accepts as request fields.

Taken from each runtime's request model in its source: oMLX 0.8.6rc1 (``api/openai_models.py``) accepts all
six. MTPLX 3.0 (``server/openai.py``) has no min_p or repetition_penalty field; its built-in values are the
same as ours (0 and off), so leaving them out changes nothing.
"""

OLLAMA_OPTIONS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "presence_penalty": "presence_penalty",
    "repetition_penalty": "repeat_penalty",
}
"""Ollama's option name for each ``SAMPLING`` key. Only the repetition penalty is named differently."""


@dataclass
class Runtime:
    """Where and how to reach one test server.

    Attributes:
        kind: ``"omlx"``, ``"mtplx"`` or ``"ollama"``. Picks the wire format and the sampling fields.
        base_url: The server's address without ``/v1``, for example ``http://127.0.0.1:8003``.
        model: The model id the server serves, sent as the request's ``model`` field.
    """

    kind: str
    base_url: str
    model: str

    @property
    def api(self) -> str:
        """The wire format: ``"ollama"`` for Ollama, ``"openai"`` for oMLX and MTPLX."""
        return "ollama" if self.kind == "ollama" else "openai"


@dataclass
class Request:
    """One chat request, the same for every runtime.

    Attributes:
        job_id: A stable name, such as ``r1/agent/openclaw-c2-high/s1q2``. It names the request in the
            results, and ``_seed`` turns it into the sampling seed.
        messages: The chat messages, in OpenAI format (``{"role": ..., "content": ...}``).
        max_tokens: The most tokens the reply may have. 1 for prefill tests, 1024 otherwise.
        thinking: The reasoning effort: ``"high"`` or ``"off"``.
        tools: The tool definitions to offer, in OpenAI format, or None for no tools.
        headers: Extra HTTP headers, for example ``{"x-session-affinity": ...}`` for OpenClaw-style turns.
        timeout_s: How long to wait, in seconds, for the connection and between streamed lines.
    """

    job_id: str
    messages: list[dict]
    max_tokens: int
    thinking: str
    tools: list[dict] | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 1800.0


@dataclass
class Chunk:
    """One piece of streamed output, as it arrived.

    Attributes:
        t: Arrival time, from ``time.time()``.
        kind: ``"reasoning"``, ``"content"`` or ``"tool_call"``.
        chars: Length in characters (0 for a tool call).
    """

    t: float
    kind: str
    chars: int


@dataclass
class Result:
    """Everything recorded about one request.

    Attributes:
        job_id: The request's job id.
        t_send: When the request was sent, from ``time.time()``.
        t_done: When the stream ended or the request failed.
        chunks: Every streamed chunk, in arrival order.
        finish_reason: The runtime's reason for stopping, such as ``"stop"``, ``"length"`` or
            ``"tool_calls"``, or None if it never said.
        usage: Token counts in one shape for all runtimes: ``prompt_tokens``, ``cached_tokens``,
            ``completion_tokens``, ``reasoning_tokens`` (None where a runtime doesn't report one) and
            ``raw``, the runtime's own numbers.
        error_kind: None if the request succeeded, otherwise ``http``, ``stream``, ``truncated``,
            ``empty`` or ``exception`` (see the module docstring).
        error: A short description of the error, or None.
        http_status: The HTTP status for ``http`` errors, otherwise None.
        content: The reply text. Saved in ``runs/`` only; never printed or committed.
        reasoning: The reasoning text, handled like ``content``.
        tool_calls: How many tool calls the reply made.
    """

    job_id: str
    t_send: float
    t_done: float = 0.0
    chunks: list[Chunk] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    error_kind: str | None = None
    error: str | None = None
    http_status: int | None = None
    content: str = ""
    reasoning: str = ""
    tool_calls: int = 0

    @property
    def ok(self) -> bool:
        """True if the request got a clean, complete answer."""
        return self.error_kind is None

    def timing(self) -> dict[str, float | None]:
        """Timings derived from the chunk arrival times and the runtime's token count.

        Returns:
            A dict with these keys. A value is None when it can't be computed, for example a failed
            request or a one-token reply.

            ttft_s: Time to first token: from sending to the first chunk of any kind.
            ttft_visible_s: From sending to the first chunk that isn't reasoning, which is when an agent's
                user starts to see an answer.
            e2e_s: From sending to the end of the stream.
            decode_tps: Decode speed in tokens per second: the runtime's completion token count, minus the
                first token, divided by the time from the first chunk to the last.
            tpot_ms: Time per output token in milliseconds, the inverse of decode_tps.
        """
        first = self.chunks[0].t if self.chunks else None
        last = self.chunks[-1].t if self.chunks else None
        visible = next((c.t for c in self.chunks if c.kind != "reasoning"), None)
        out = self.usage.get("completion_tokens") or 0
        span = (last - first) if first is not None and last is not None else 0.0
        return {
            "ttft_s": (first - self.t_send) if first is not None else None,
            "ttft_visible_s": (visible - self.t_send) if visible is not None else None,
            "e2e_s": self.t_done - self.t_send,
            "decode_tps": (out - 1) / span if out > 1 and span > 0 else None,
            "tpot_ms": 1000 * span / (out - 1) if out > 1 and span > 0 else None,
        }

    def record(self) -> dict:
        """The Result as one JSON-able dict, for a line of ``requests.jsonl``.

        Includes every attribute except ``content`` and ``reasoning`` (the reply text goes to a separate
        file), plus ``ok`` and the keys from ``timing()``.
        """
        d = asdict(self)
        for k in ("content", "reasoning"):
            d.pop(k)
        d["ok"] = self.ok
        d.update(self.timing())
        return d


def build_body(rt: Runtime, req: Request) -> dict:
    """Build the JSON request body for this runtime.

    Both formats get the messages, streaming on, the reply cap, the thinking level, the fixed sampling
    settings and the job's seed. Ollama gets them as ``options`` plus ``think``. The OpenAI-style runtimes
    get them as top-level fields, plus ``stream_options.include_usage`` so the last event carries the token
    counts, and ``tool_choice: auto`` when there are tools. The reply cap is sent as both ``max_tokens`` and
    ``max_completion_tokens`` because the runtimes differ in which one they read. Ollama's messages go
    through ``ollama_messages`` first.

    Args:
        rt: The runtime to send to.
        req: The request.

    Returns:
        The body as a dict, ready for ``json.dumps``.
    """
    seed = _seed(req.job_id)
    if rt.api == "ollama":
        opts = {OLLAMA_OPTIONS[k]: v for k, v in SAMPLING.items()}
        opts.update(num_predict=req.max_tokens, seed=seed)
        body = {
            "model": rt.model,
            "messages": ollama_messages(req.messages),
            "stream": True,
            "think": req.thinking if req.thinking != "off" else False,
            "options": opts,
        }
        if req.tools:
            body["tools"] = req.tools
        return body
    body = {
        "model": rt.model,
        "messages": req.messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": req.max_tokens,
        "max_completion_tokens": req.max_tokens,
        "reasoning_effort": req.thinking,
        "seed": seed,
        **{k: SAMPLING[k] for k in OPENAI_FIELDS[rt.kind]},
    }
    if req.tools:
        body["tools"] = req.tools
        body["tool_choice"] = "auto"
    return body


def ollama_messages(messages: list[dict]) -> list[dict]:
    """Return the messages in the shape Ollama's native ``/api/chat`` accepts.

    OpenAI-style history, such as Hermes's, carries each tool call's ``function.arguments`` as a JSON
    string. Ollama wants an object there and answers HTTP 400 ("Value looks like object, but can't find
    closing '}' symbol") otherwise. Ollama's own OpenAI-compatible endpoint makes the same conversion.
    Arguments that are already objects, or that aren't valid JSON, are left as they are. The input isn't
    changed.

    Args:
        messages: Chat messages in OpenAI format.

    Returns:
        The messages, copied where a tool call needed converting.
    """
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        if calls:
            fixed = []
            for tc in calls:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        pass
                    else:
                        tc = {**tc, "function": {**fn, "arguments": args}}
                fixed.append(tc)
            m = {**m, "tool_calls": fixed}
        out.append(m)
    return out


def send(rt: Runtime, req: Request) -> Result:
    """Send one request, stream the answer, and record it.

    Blocks until the stream ends or fails. Safe to call from several threads at once; ``drive`` does that to
    send concurrent requests.

    Args:
        rt: The runtime to send to.
        req: The request.

    Returns:
        The Result. It never raises: a failure is recorded in ``error_kind`` and ``error``, and ``ok`` is
        False.
    """
    path = "/api/chat" if rt.api == "ollama" else "/v1/chat/completions"
    http = urllib.request.Request(
        rt.base_url.rstrip("/") + path,
        data=json.dumps(build_body(rt, req)).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer bench", **req.headers},
    )
    r = Result(job_id=req.job_id, t_send=time.time())
    try:
        with urllib.request.urlopen(http, timeout=req.timeout_s) as resp:
            finished = _read_ollama(resp, r) if rt.api == "ollama" else _read_sse(resp, r)
        if r.error_kind is None and not finished:
            r.error_kind, r.error = "truncated", "stream ended without its end marker"
    except urllib.error.HTTPError as e:
        r.error_kind, r.http_status = "http", e.code
        r.error = f"HTTP {e.code}: {_snippet(e.read())}"
        e.close()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        r.error_kind, r.error = "exception", f"{type(e).__name__}: {e}"
    except Exception as e:  # malformed stream etc.: still a data point, never a crash
        r.error_kind, r.error = "exception", f"{type(e).__name__}: {e}"
    r.t_done = time.time()
    if r.error_kind is None and req.max_tokens > 1 and not (r.usage.get("completion_tokens") or r.chunks):
        r.error_kind, r.error = "empty", "no tokens came back"
    return r


# ---------------------------------------------------------------- stream readers


def _read_sse(resp, r: Result) -> bool:
    """Read an OpenAI-style SSE stream into ``r``.

    Each ``data:`` line is one JSON event. Records reasoning, content and tool-call chunks, the usage block
    and the finish reason, and sets a ``stream`` error if an event carries an error object or finish_reason
    ``"error"``.

    Returns:
        True if the stream reached ``data: [DONE]``; False if it ended before that.
    """
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return True
        chunk = json.loads(data)
        if chunk.get("error"):
            r.error_kind, r.error = "stream", _snippet(json.dumps(chunk["error"]))
        if chunk.get("usage"):
            r.usage = _usage_openai(chunk["usage"])
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            _add(r, "reasoning", d.get("reasoning_content") or d.get("reasoning") or "")
            _add(r, "content", d.get("content") or "")
            for _ in d.get("tool_calls") or []:
                r.tool_calls += 1
                r.chunks.append(Chunk(time.time(), "tool_call", 0))
            fr = ch.get("finish_reason")
            if fr:
                r.finish_reason = fr
                if fr == "error" and r.error_kind is None:
                    r.error_kind, r.error = "stream", "finish_reason=error"
    return False


def _read_ollama(resp, r: Result) -> bool:
    """Read an Ollama stream (one JSON object per line) into ``r``.

    Records thinking, content and tool-call chunks. The last line (``done: true``) carries the finish reason
    and the token counts. A line with an ``error`` key sets a ``stream`` error.

    Returns:
        True if a ``done: true`` line or an error line arrived; False if the stream ended before either.
    """
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("error"):
            r.error_kind, r.error = "stream", _snippet(str(obj["error"]))
            return True
        msg = obj.get("message") or {}
        _add(r, "reasoning", msg.get("thinking") or "")
        _add(r, "content", msg.get("content") or "")
        for _ in msg.get("tool_calls") or []:
            r.tool_calls += 1
            r.chunks.append(Chunk(time.time(), "tool_call", 0))
        if obj.get("done"):
            r.finish_reason = obj.get("done_reason")
            r.usage = _usage_ollama(obj)
            return True
    return False


def _add(r: Result, kind: str, text: str) -> None:
    """Record a text chunk on ``r``, timestamped now. Empty text is ignored."""
    if text:
        r.chunks.append(Chunk(time.time(), kind, len(text)))
        if kind == "reasoning":
            r.reasoning += text
        else:
            r.content += text


# ---------------------------------------------------------------- usage, normalized


def _usage_openai(u: dict) -> dict:
    """Turn an OpenAI-style usage block into the shape ``Result.usage`` documents."""
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "raw": u,
    }


def _usage_ollama(o: dict) -> dict:
    """Turn Ollama's final line into the shape ``Result.usage`` documents.

    Ollama reports token counts and its own timings in nanoseconds, kept under ``raw``. It reports no
    cached-token or reasoning-token count, so those are None.
    """
    keys = (
        "prompt_eval_count",
        "eval_count",
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
    )
    return {
        "prompt_tokens": o.get("prompt_eval_count"),
        "cached_tokens": None,
        "completion_tokens": o.get("eval_count"),
        "reasoning_tokens": None,
        "raw": {k: o.get(k) for k in keys},
    }


def _seed(job_id: str) -> int:
    """Turn a job id into a sampling seed between 0 and 2**31 - 2.

    A simple polynomial hash rather than Python's ``hash()``, which changes between processes. The same job
    id always gives the same seed, on every runtime and in every run.
    """
    h = 0
    for b in job_id.encode():
        h = (h * 131 + b) % 2_147_483_647
    return h


def _snippet(b: bytes | str, n: int = 300) -> str:
    """The first ``n`` characters of an error body, for ``Result.error``."""
    s = b.decode("utf-8", "replace") if isinstance(b, bytes) else b
    return s[:n]
