"""The dashboard's backend: a read-only JSON API plus the built frontend (design doc, section 5.1).

Run it from ``qwen4/``::

    uv run python -m dashboard.server [--host 0.0.0.0] [--port 8790]

Endpoints
---------
    GET /api/status    the queue runner's status (``runs/v2/status.json``), plus live readings while it runs:
                       machine samples from the last 10 minutes (across units) and the running unit's memory
    GET /api/queue     the queue's lines, each with its units done out of total and its state
    GET /api/results   every unit summary in ``results/v2/``, without its per-request rows
    GET /              the frontend from ``web/dist/`` (build it with ``npm run build`` in ``web/``)

What it never serves
--------------------
It reads ``runs/v2/`` only for ``status.json``, the ``machine.jsonl`` of units written in the last
``LIVE_WINDOW_S`` and the current unit's ``process.jsonl``, and passes on only the numeric fields named in ``MACHINE_FIELDS``. It never opens
``requests.jsonl``, ``replies.jsonl`` or anything in ``private/``. As a last check, ``scrub`` drops any string
longer than ``MAX_STRING`` from every answer, so a text field that slipped into a summary still can't leave.

Load on the machine
-------------------
While it runs, ``runs/v2/dashboard.pid`` holds its process id, and every unit samples its CPU and memory
as ``process.dashboard`` in the unit summary.
Each answer is cached for ``CACHE_S`` seconds, so many open browser tabs cost one set of reads. The frontend
polls every few seconds. Live readings come from the tail of each file, not the whole file.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

QWEN4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QWEN4))

from bench import run_queue, units  # noqa: E402

DIST = QWEN4 / "dashboard/web/dist"
PORT = 8790
CACHE_S = 2.0
MAX_STRING = 300
TAIL_BYTES = 256 * 1024
LIVE_WINDOW_S = 600.0
"""The live charts show this many seconds of machine samples, from the newest one back, across units."""
LIVE_TAIL_BYTES = 1024 * 1024
"""Enough of a unit's ``machine.jsonl`` for ``LIVE_WINDOW_S`` at macmon's 1 s interval (about 870 bytes a line)."""
STALE_S = 120.0
"""A "running" status older than this, with no unit running, means the runner may have died."""

MACHINE_FIELDS = (
    "t",
    "sys_power",
    "all_power",
    "gpu_power",
    "cpu_power",
    "gpu_temp_c",
    "cpu_temp_c",
    "ram_used_bytes",
    "swap_used_bytes",
    "memory_pressure_pct",
    "gpu_active_ratio",
)
STATUS_FIELDS = (
    "state",
    "queue",
    "queue_started",
    "elapsed_s",
    "current",
    "lines_total",
    "lines_done",
    "units_done",
    "units_total",
    "left_s",
    "failures",
    "updated",
    "notebook",
    "unit",
    "unit_started",
    "unit_requests",
    "unit_expected",
)


# ---------------------------------------------------------------- reading


def scrub(obj, limit: int = MAX_STRING):
    """Return ``obj`` with every string longer than ``limit`` removed (from dicts and lists alike)."""
    if isinstance(obj, dict):
        return {k: scrub(v, limit) for k, v in obj.items() if not (isinstance(v, str) and len(v) > limit)}
    if isinstance(obj, list):
        return [scrub(v, limit) for v in obj if not (isinstance(v, str) and len(v) > limit)]
    return obj


def tail_jsonl(path: Path, max_bytes: int = TAIL_BYTES) -> list[dict]:
    """The complete JSON lines in the last ``max_bytes`` of ``path``. Empty if it's missing."""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return []
    lines = data.split(b"\n")
    if size > max_bytes:
        lines = lines[1:]  # the first one is probably cut
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def read_json(path: Path) -> dict:
    """``path`` parsed, or ``{}`` if it's missing or unreadable."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def recent_machine(now: float) -> list[dict]:
    """Machine samples from the last ``LIVE_WINDOW_S`` before the newest one, from every unit written in
    that time, oldest first. The charts break the line where units change (no samples while servers swap)."""
    rows = []
    for path in units.RUNS.glob("*/*/*/r*/machine.jsonl"):
        try:
            if path.stat().st_mtime < now - LIVE_WINDOW_S:
                continue
        except OSError:
            continue
        for r in tail_jsonl(path, LIVE_TAIL_BYTES):
            if isinstance(r.get("t"), (int, float)):
                rows.append({k: r.get(k) for k in MACHINE_FIELDS})
    if not rows:
        return []
    since = max(r["t"] for r in rows) - LIVE_WINDOW_S
    return sorted((r for r in rows if r["t"] >= since), key=lambda r: r["t"])


def status() -> dict:
    """The runner's status, plus live readings: machine samples from the last ``LIVE_WINDOW_S``, and
    process memory from the running unit."""
    raw = read_json(units.status_file())
    out = {k: raw.get(k) for k in STATUS_FIELDS}
    now = time.time()
    out["now"] = now
    live = None
    unit_running = False
    if raw.get("state") == "running":
        unit_key = raw.get("unit")
        last = {}
        if isinstance(unit_key, str) and ".." not in unit_key:
            unit_dir = units.RUNS / unit_key
            unit_running = unit_dir.is_dir() and not (unit_dir / "done").exists()
            if unit_running:
                proc = tail_jsonl(unit_dir / "process.jsonl", 16 * 1024)
                last = proc[-1] if proc else {}
        machine = recent_machine(now)
        if unit_running or machine:
            live = {
                "unit": unit_key if unit_running else None,
                "window_s": LIVE_WINDOW_S,
                "machine": machine,
                "process": {
                    name: {"footprint_bytes": (last.get(name) or {}).get("footprint_bytes")}
                    for name in ("server", "client")
                },
            }
    out["live"] = live
    quiet = now - (raw.get("updated") or 0) > STALE_S
    out["stale"] = bool(raw.get("state") == "running" and not unit_running and quiet)
    return out


def queue() -> dict:
    """The queue's lines with their progress. The queue is the one in status, else ``bench/queue.txt``."""
    raw = read_json(units.status_file())
    path = Path(raw["queue"]) if raw.get("queue") else run_queue.QUEUE
    if not path.exists():
        path = run_queue.QUEUE
    entries = run_queue.parse(path.read_text())
    failed = {f.get("line") for f in raw.get("failures") or [] if isinstance(f, dict)}
    current = raw.get("current") if raw.get("state") == "running" else None
    lines = []
    for e in entries:
        us = e.units()
        done = sum(u.done for u in us)
        state = (
            "done"
            if done == len(us)
            else "running"
            if e.name == current
            else "failed"
            if e.name in failed
            else "pending"
        )
        lines.append(
            {
                "name": e.name,
                "config": e.config,
                "phase": e.phase,
                "rep": e.rep,
                "units_done": done,
                "units_total": len(us),
                "state": state,
                "estimate_s": run_queue.remaining_s([e]),
            }
        )
    return {"queue": str(path.relative_to(QWEN4)) if path.is_relative_to(QWEN4) else path.name, "lines": lines}


def results() -> dict:
    """Every unit summary, without per-request rows, newest repetition last."""
    out = []
    for f in sorted(units.RESULTS.glob("*/*/*/r*.json")):
        s = read_json(f)
        if not s.get("unit"):
            continue
        s.pop("requests", None)
        out.append(s)
    return {"summaries": out}


ROUTES = {"/api/status": status, "/api/queue": queue, "/api/results": results}


# ---------------------------------------------------------------- serving


class Cache:
    """Answers kept for ``ttl`` seconds, so many browser tabs cost one set of reads."""

    def __init__(self, ttl: float = CACHE_S):
        self.ttl = ttl
        self.lock = threading.Lock()
        self.items: dict[str, tuple[float, bytes]] = {}

    def get(self, key: str, make) -> bytes:
        """The cached body for ``key``, or ``make()`` encoded as JSON if it's missing or old."""
        with self.lock:
            hit = self.items.get(key)
            if hit and time.time() - hit[0] < self.ttl:
                return hit[1]
        body = json.dumps(scrub(make()), default=str).encode()
        with self.lock:
            self.items[key] = (time.time(), body)
        return body


CACHE = Cache()

NOT_BUILT = b"""<!doctype html><meta charset=utf-8><title>qwen4 dashboard</title>
<body style="font:15px system-ui;margin:3em">
<p>The frontend isn't built yet. In <code>qwen4/dashboard/web</code>, run <code>npm install</code> and
<code>npm run build</code>. The API works already: <a href=/api/status>/api/status</a>,
<a href=/api/queue>/api/queue</a>, <a href=/api/results>/api/results</a>.</p>"""


class Handler(BaseHTTPRequestHandler):
    """GET only: the API routes, then static files from ``DIST``."""

    server_version = "qwen4-dashboard"

    def log_message(self, *args):
        pass

    def send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        """Send one complete response."""
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        route = ROUTES.get(path)
        if route:
            try:
                self.send(200, CACHE.get(path, route), "application/json")
            except Exception as e:  # a half-written file etc.: report it, keep serving
                self.send(500, json.dumps({"error": type(e).__name__}).encode(), "application/json")
            return
        self.static(path)

    def static(self, path: str) -> None:
        """A file from ``DIST``, or ``index.html`` for the app's own paths. Nothing outside ``DIST``."""
        if not (DIST / "index.html").exists():
            self.send(200, NOT_BUILT, "text/html; charset=utf-8")
            return
        target = (DIST / path.lstrip("/")).resolve()
        if not target.is_relative_to(DIST.resolve()) or not target.is_file():
            target = DIST / "index.html"
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        immutable = "/assets/" in path  # Vite puts a content hash in these names
        self.send(200, target.read_bytes(), ctype, "public, max-age=31536000, immutable" if immutable else "no-cache")


def main(argv: list[str] | None = None) -> int:
    """The command line. See the module docstring."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="0.0.0.0", help="address to listen on (default: all, for the LAN)")
    p.add_argument("--port", type=int, default=PORT, help=f"port (default: {PORT})")
    a = p.parse_args(argv)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    pid_file = units.RUNS / "dashboard.pid"  # so units sample this process's CPU and memory
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{os.getpid()}\n")
    print(f"dashboard on http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pid_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
