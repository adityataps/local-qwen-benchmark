"""Request engine: send one streaming chat request to a runtime and record everything about it.

Two wire formats:
  "openai"  oMLX and MTPLX: POST {base}/v1/chat/completions, server-sent events (SSE)
  "ollama"  Ollama: POST {base}/api/chat, newline-delimited JSON (its OpenAI endpoint drops top_k and min_p)

Every request carries the same fixed sampling settings (SAMPLING) and a per-job seed, so the runtimes are
compared on equal terms (design doc, section 3.1).

What is recorded (Result):
  - send time, and the arrival time of every streamed chunk with its kind (reasoning / content / tool call)
    and its length in characters. A chunk can hold several tokens (speculative decoding often emits a run of
    accepted tokens at once), so chunk times are what the wire shows, not per-token times.
  - the usage block the runtime reports (prompt, cached, completion, reasoning tokens) and the finish reason.
  - errors. Anything that isn't a clean, complete answer is an error, recorded and never raised:
      http      the server answered with an HTTP error status (e.g. MTPLX's 409 "session already in flight")
      stream    the stream reported an error itself (finish_reason "error", or an error object)
      truncated the stream ended without its end marker ([DONE], or Ollama's done: true)
      empty     no tokens came back although max_tokens > 1
      exception the connection failed or timed out
    The Dec 11 harness counted a finish_reason "error" stream as a success; this module never does.

The reply text is kept on the Result for the caller to store in runs/ (never committed); this module never
prints it. Stdlib only.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

# Qwen4's published defaults, sent explicitly on every request to every runtime (design doc, section 3.1).
SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

# Which of SAMPLING each OpenAI-style runtime accepts as a request field (from its request model's source):
# oMLX 0.8.6rc1 api/openai_models.py has all six; MTPLX 3.0 server/openai.py has no min_p or
# repetition_penalty (its defaults are the same values, 0 and off).
OPENAI_FIELDS = {
    "omlx": ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"),
    "mtplx": ("temperature", "top_p", "top_k", "presence_penalty"),
}
# Ollama's native option names for the same settings.
OLLAMA_OPTIONS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "presence_penalty": "presence_penalty",
    "repetition_penalty": "repeat_penalty",
}


@dataclass
class Runtime:
    """Where and how to reach one test server."""

    kind: str  # "omlx" | "mtplx" | "ollama"
    base_url: str  # e.g. http://127.0.0.1:8003 (no /v1)
    model: str  # the model id the server serves

    @property
    def api(self) -> str:
        return "ollama" if self.kind == "ollama" else "openai"


@dataclass
class Request:
    job_id: str  # stable id, e.g. "agent/openclaw/s1q2"; also seeds the sampler
    messages: list[dict]
    max_tokens: int
    thinking: str  # "high" | "off"
    tools: list[dict] | None = None
    headers: dict[str, str] = field(default_factory=dict)  # e.g. {"x-session-affinity": ...} for OpenClaw jobs
    timeout_s: float = 1800.0


@dataclass
class Chunk:
    t: float  # arrival time (time.time())
    kind: str  # "reasoning" | "content" | "tool_call"
    chars: int


@dataclass
class Result:
    job_id: str
    t_send: float
    t_done: float = 0.0
    chunks: list[Chunk] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)  # normalized, see _usage_openai / _usage_ollama
    error_kind: str | None = None  # http | stream | truncated | empty | exception
    error: str | None = None
    http_status: int | None = None
    content: str = ""  # reply text: stored in runs/ only, never printed or committed
    reasoning: str = ""
    tool_calls: int = 0

    @property
    def ok(self) -> bool:
        return self.error_kind is None

    def timing(self) -> dict[str, float | None]:
        """Derived timings. decode_tps uses the runtime's completion token count over the streaming span."""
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
        """One JSON-able line for requests.jsonl, without the reply text (that goes to a separate file)."""
        d = asdict(self)
        for k in ("content", "reasoning"):
            d.pop(k)
        d["ok"] = self.ok
        d.update(self.timing())
        return d


def build_body(rt: Runtime, req: Request) -> dict:
    """The request body for this runtime, with the fixed sampling settings and a per-job seed."""
    seed = _seed(req.job_id)
    if rt.api == "ollama":
        opts = {OLLAMA_OPTIONS[k]: v for k, v in SAMPLING.items()}
        opts.update(num_predict=req.max_tokens, seed=seed)
        body = {
            "model": rt.model,
            "messages": req.messages,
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


def send(rt: Runtime, req: Request) -> Result:
    """Send one request and stream the answer. Never raises; failures are recorded on the Result."""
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
    """OpenAI-style SSE. Returns True if the stream reached [DONE]."""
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
    """Ollama NDJSON. Returns True if a line with done: true arrived."""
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
    if text:
        r.chunks.append(Chunk(time.time(), kind, len(text)))
        if kind == "reasoning":
            r.reasoning += text
        else:
            r.content += text


# ---------------------------------------------------------------- usage, normalized


def _usage_openai(u: dict) -> dict:
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "raw": u,
    }


def _usage_ollama(o: dict) -> dict:
    """Ollama reports counts and server-side durations (ns). It has no cached-token or reasoning-token count."""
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
    """A stable 31-bit seed from the job id (no hash randomization across processes)."""
    h = 0
    for b in job_id.encode():
        h = (h * 131 + b) % 2_147_483_647
    return h


def _snippet(b: bytes | str, n: int = 300) -> str:
    s = b.decode("utf-8", "replace") if isinstance(b, bytes) else b
    return s[:n]
