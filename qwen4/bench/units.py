"""Units: the smallest resumable piece of the benchmark (design doc, section 5).

A unit is one config × one phase × one cell × one repetition, for example ``omlx-lmtp`` / ``decode`` /
``c2-high`` / repetition 1. ``run_phase`` runs one phase's units for one config and repetition against a
freshly started server; that's what one notebook does.

Each unit writes to its own folder, ``runs/v2/<config>/<phase>/<cell>/r<rep>/`` (never committed)::

    requests.jsonl   One line per finished request (``Result.record()`` plus its role), written as it
                     finishes. No reply text.
    replies.jsonl    The reply and reasoning text, by job id. Kept in runs/ only, for later checks.
    machine.jsonl    macmon, every second.
    process.jsonl    The server's and this process's memory footprint and CPU, every second.
    runtime.jsonl    The runtime's status endpoint (oMLX /api/status, MTPLX snapshot, Ollama /api/ps).
    summary.json     The unit's summary (``summarize``).
    done             Written last. A unit with ``done`` is skipped when the phase runs again.

The summary is also written to ``results/v2/<config>/<phase>/<cell>/r<rep>.json``, which is committed. It
holds numbers and short labels only: ``write_summary`` refuses any string longer than ``MAX_LABEL``
characters, so reply text, prompts and error messages can't end up there.

Resuming: a unit folder without ``done`` is from a unit that was stopped partway. It's moved aside to
``r<rep>.aborted-<UTC time>`` and the unit runs again from the start.

Stopping: ``touch runs/v2/STOP`` makes ``run_phase`` stop before its next unit. The server is stopped
cleanly and the finished units are kept.

Repetition 0 is for the smoke run. It's stored like the others and left out of the comparison.
"""

from __future__ import annotations

import json
import os
import statistics
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from bench import drive, servers, telemetry, workloads
from bench.workloads import Cell

QWEN4 = Path(__file__).resolve().parents[1]
RUNS = QWEN4 / "runs/v2"
"""Unit folders, status and the STOP file. Gitignored."""
RESULTS = QWEN4 / "results/v2"
"""Committed per-unit summaries."""

PHASES = ("prefill", "decode", "agent")
REPETITIONS = (1, 2, 3)
SPOT_CHECK = {"omlx085-lmtp": {"phases": ("decode", "agent"), "reps": (1,)}}
"""Configs that run fewer phases or repetitions. The 0.8.5 spot check runs decode and agent once."""

PROCESS_SLACK_S = 1.5
"""Seconds added on each side of a unit's window when summarizing process samples (taken every second)."""

MAX_LABEL = 100
"""The longest string a committed summary may hold."""

MACMON_COMMAND: list[str] | None = None
"""The macmon command, or None for ``telemetry.MacmonSampler``'s default. Tests replace it."""


def stop_file() -> Path:
    """The file that asks a run to stop after the current unit."""
    return RUNS / "STOP"


def status_file() -> Path:
    """The live status that the run queue, notebooks and dashboard read."""
    return RUNS / "status.json"


@dataclass(frozen=True)
class Unit:
    """One config × phase × cell × repetition.

    Attributes:
        config: A config name from ``servers.CONFIGS``.
        phase: ``"prefill"``, ``"decode"`` or ``"agent"``.
        cell: The cell, from ``workloads.cells``.
        rep: The repetition: 1-3, or 0 for the smoke run.
    """

    config: str
    phase: str
    cell: Cell
    rep: int

    @property
    def key(self) -> str:
        """``<config>/<phase>/<cell>/r<rep>``: the unit's name, and its path under runs/ and results/."""
        return f"{self.config}/{self.phase}/{self.cell.name}/r{self.rep}"

    @property
    def dir(self) -> Path:
        """The unit's folder under runs/."""
        return RUNS / self.key

    @property
    def summary_path(self) -> Path:
        """The committed copy of the summary."""
        return RESULTS / f"{self.key}.json"

    @property
    def done(self) -> bool:
        """True once the unit finished and wrote its summary."""
        return (self.dir / "done").exists()


def phases_for(config: str) -> tuple[str, ...]:
    """The phases a config runs."""
    return SPOT_CHECK.get(config, {}).get("phases", PHASES)


def reps_for(config: str) -> tuple[int, ...]:
    """The repetitions a config runs."""
    return SPOT_CHECK.get(config, {}).get("reps", REPETITIONS)


def units(config: str, phase: str, rep: int, cells: list[str] | None = None) -> list[Unit]:
    """The units of one phase for one config and repetition, in the order they run.

    Args:
        config: A config name.
        phase: The phase.
        rep: The repetition.
        cells: Only these cell names (for the smoke run), in the phase's own order. None for all.

    Raises:
        ValueError: An unknown config, or a cell name the phase doesn't have.
    """
    if config not in servers.CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    all_cells = workloads.cells(phase)
    if cells is not None:
        unknown = set(cells) - {c.name for c in all_cells}
        if unknown:
            raise ValueError(f"{phase} has no cells {sorted(unknown)}")
        all_cells = [c for c in all_cells if c.name in cells]
    return [Unit(config, phase, c, rep) for c in all_cells]


# ---------------------------------------------------------------- running


def run_phase(
    config: str,
    phase: str,
    rep: int,
    cells: list[str] | None = None,
    quiet_production: bool = True,
) -> dict:
    """Run one phase's unfinished units for one config and repetition, on a freshly started server.

    If every unit is already done, no server is started. Otherwise the server is started, load-checked and
    warmed up, the units run in order, and the server is stopped (its caches recorded and deleted) even if
    a unit fails. Before each unit it checks the STOP file.

    Args:
        config: A config name.
        phase: The phase.
        rep: The repetition.
        cells: Only these cells (smoke run); None for all.
        quiet_production: Passed to ``Server.start``: refuse to run while production is up.

    Returns:
        ``{"done": [keys run now], "skipped": [keys already done], "stopped": bool, "server": folder}``.

    Raises:
        servers.ServerError: The server didn't start, failed its load check, or exited during a unit. The
            unit it was running stays unfinished, so a later run redoes it.
    """
    todo = units(config, phase, rep, cells)
    out = {"done": [], "skipped": [u.key for u in todo if u.done], "stopped": False, "server": None}
    todo = [u for u in todo if not u.done]
    if not todo:
        return out
    update_status(notebook=f"{config}/{phase}/r{rep}", unit=None, phase_units=len(todo) + len(out["skipped"]))
    with servers.Server(servers.CONFIGS[config]).start(quiet_production=quiet_production) as srv:
        out["server"] = str(srv.workdir)
        srv.load_check()
        srv.warm_up()
        for u in todo:
            if stop_file().exists():
                out["stopped"] = True
                break
            run_unit(u, srv)
            out["done"].append(u.key)
    update_status(unit=None)
    return out


def dashboard_pid() -> int | None:
    """The dashboard backend's process id, from ``runs/v2/dashboard.pid``, if that process is alive."""
    try:
        pid = int((RUNS / "dashboard.pid").read_text().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return None
    return pid


def process_roots(srv: servers.Server) -> dict[str, int]:
    """The process trees a unit samples: the server, this client, and the dashboard if it's running.

    The dashboard is sampled so its cost shows next to the measurements (design doc, section 5.1).
    """
    roots = {"server": srv.proc.pid, "client": os.getpid()}
    pid = dashboard_pid()
    if pid and pid not in roots.values():
        roots["dashboard"] = pid
    return roots


class UnitFailed(RuntimeError):
    """Every measured request in a unit failed, so the unit isn't marked done."""


def run_unit(unit: Unit, srv: servers.Server) -> dict:
    """Run one unit against a running server and write its files. Returns the summary.

    A unit whose measured requests all failed gets its files and summary but no ``done``, so the run stops
    there and the unit runs again next time: a systematic failure shouldn't pass as a finished unit.

    Raises:
        servers.ServerError: The server process exited during the unit. ``done`` is not written.
        UnitFailed: Every measured request failed. ``done`` is not written.
    """
    _set_aside(unit)
    unit.dir.mkdir(parents=True)
    kind, work = _workload(unit)
    expected = sum(len(b) for b in work) if kind == "batches" else sum(1 + len(c.turns) for c in work)
    update_status(unit=unit.key, unit_started=time.time(), unit_requests=0, unit_expected=expected)

    lock = threading.Lock()
    rows: list[dict] = []
    req_f = (unit.dir / "requests.jsonl").open("a")
    rep_f = (unit.dir / "replies.jsonl").open("a")

    def on_result(r, role):
        rec = {"role": role, **r.record()}
        with lock:
            rows.append(rec)
            req_f.write(json.dumps(rec) + "\n")
            req_f.flush()
            rep_f.write(json.dumps({"job_id": r.job_id, "content": r.content, "reasoning": r.reasoning}) + "\n")
            rep_f.flush()
            update_status(unit_requests=len(rows))

    caches = srv.launch.cache_dirs
    cache_before = {d.name: telemetry.dir_bytes(d) for d in caches}
    offset = srv.log_offset()
    samplers = [
        telemetry.MacmonSampler(unit.dir / "machine.jsonl", command=MACMON_COMMAND),
        telemetry.ProcessSampler(unit.dir / "process.jsonl", process_roots(srv)),
        telemetry.StatusPoller.for_runtime(srv.cfg.kind, srv.base_url, unit.dir / "runtime.jsonl"),
    ]
    for s in samplers:
        s.start()
    t0 = time.time()
    try:
        if kind == "batches":
            drive.run_batches(srv.runtime, work, on_result)
        else:
            drive.run_conversations(srv.runtime, work, unit.cell.concurrency, on_result)
    finally:
        t1 = time.time()
        time.sleep(1.5)  # one more sample after the last request, and time for the runtime's last log lines
        for s in samplers:
            s.stop()
        req_f.close()
        rep_f.close()
    if srv.proc.poll() is not None:
        raise servers.ServerError(f"{srv.cfg.name} exited with {srv.proc.returncode} during {unit.key}")

    summary = summarize(
        unit,
        rows,
        t0,
        t1,
        machine=telemetry.read_jsonl(unit.dir / "machine.jsonl"),
        process=telemetry.read_jsonl(unit.dir / "process.jsonl"),
        spec=telemetry.spec_stats(
            srv.cfg.kind,
            t0,
            t1,
            log=srv.log_path,
            log_offset=offset,
            status=telemetry.read_jsonl(unit.dir / "runtime.jsonl"),
        ),
        cache_bytes={"before": cache_before, "after": {d.name: telemetry.dir_bytes(d) for d in caches}},
        server=srv.info,
    )
    write_summary(unit, summary)
    counts = summary["counts"]
    if counts["measured"] and not counts["ok"]:
        raise UnitFailed(f"{unit.key}: all {counts['measured']} measured requests failed: {counts['errors']}")
    (unit.dir / "done").write_text(datetime.now(UTC).isoformat() + "\n")
    _record_duration(unit, t1 - t0)
    return summary


def _workload(unit: Unit) -> tuple[str, list]:
    """``("batches", [[Request, ...], ...])`` for prefill and decode, ``("conversations", [...])`` for agent."""
    if unit.phase == "agent":
        return "conversations", workloads.conversations(unit.cell, unit.rep)
    return "batches", workloads.batches(unit.cell, unit.rep)


def _set_aside(unit: Unit) -> None:
    """Move an unfinished unit's folder to ``r<rep>.aborted-<UTC time>``, so the unit starts clean."""
    if unit.dir.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        unit.dir.rename(unit.dir.with_name(f"{unit.dir.name}.aborted-{stamp}"))


# ---------------------------------------------------------------- summaries

REQUEST_FIELDS = (
    "job_id", "role", "ok", "error_kind", "http_status", "finish_reason", "t_send", "t_done",
    "ttft_s", "ttft_visible_s", "e2e_s", "decode_tps", "tpot_ms", "tool_calls",
)  # fmt: skip
"""The per-request fields a committed summary keeps. Error messages are left out (they quote the server)."""
USAGE_FIELDS = ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")


def summarize(
    unit: Unit,
    rows: list[dict],
    t0: float,
    t1: float,
    machine: list[dict] | None = None,
    process: list[dict] | None = None,
    spec: dict | None = None,
    cache_bytes: dict | None = None,
    server: dict | None = None,
) -> dict:
    """The unit's summary: what's committed, and what the comparison reads.

    Args:
        unit: The unit.
        rows: Its request records, as ``run_unit`` collected them (``role`` plus ``Result.record()``).
        t0, t1: When its requests started and finished.
        machine, process: The sampler rows.
        spec: From ``telemetry.spec_stats``.
        cache_bytes: Cache folder sizes before and after.
        server: The server's ``info`` (only its version, model and load time are kept).

    Returns:
        A dict with:
            unit: config, phase, cell name and fields, rep.
            window: t0, t1, duration_s.
            counts: measured, ok, primes, errors by kind.
            latency: ttft_s, ttft_visible_s, e2e_s, decode_tps, tpot_ms, prefill_tps (per request, measured
                and ok): n, mean, median, p10, p90, min, max.
            totals: prompt, cached and completion tokens; wall_s (first send to last answer of the measured
                requests) and completion_tps (completion tokens / wall_s); for prefill, prefill_tps
                (uncached prompt tokens / time from first send to the last first token).
            machine, process, spec, cache_bytes, server.
            requests: one row per request with ``REQUEST_FIELDS`` and ``USAGE_FIELDS``.
    """
    measured = [r for r in rows if r["role"] == "measured"]
    ok = [r for r in measured if r["ok"]]
    for r in ok:
        u = r.get("usage") or {}
        fresh = (u.get("prompt_tokens") or 0) - (u.get("cached_tokens") or 0)
        r["prefill_tps"] = fresh / r["ttft_s"] if r.get("ttft_s") and fresh > 0 else None

    def total(key, rs=ok):
        return sum((r.get("usage") or {}).get(key) or 0 for r in rs)

    wall = (max(r["t_done"] for r in measured) - min(r["t_send"] for r in measured)) if measured else None
    totals = {k: total(k) for k in USAGE_FIELDS}
    totals["wall_s"] = wall
    totals["completion_tps"] = totals["completion_tokens"] / wall if wall else None
    if unit.phase == "prefill" and ok:
        first_tokens = [r["t_send"] + r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
        span = max(first_tokens) - min(r["t_send"] for r in ok) if first_tokens else None
        fresh = totals["prompt_tokens"] - totals["cached_tokens"]
        totals["prefill_tps"] = fresh / span if span else None

    return {
        "unit": {
            "key": unit.key,
            "config": unit.config,
            "phase": unit.phase,
            "cell": unit.cell.name,
            "concurrency": unit.cell.concurrency,
            "thinking": unit.cell.thinking,
            "size": unit.cell.size,
            "envelope": unit.cell.envelope,
            "rep": unit.rep,
        },
        "window": {"t0": t0, "t1": t1, "duration_s": t1 - t0},
        "counts": {
            "measured": len(measured),
            "ok": len(ok),
            "primes": len(rows) - len(measured),
            "primes_ok": sum(r["ok"] for r in rows if r["role"] != "measured"),
            "errors": dict(Counter(r["error_kind"] for r in measured if not r["ok"])),
        },
        "latency": {
            k: _stats([r.get(k) for r in ok])
            for k in ("ttft_s", "ttft_visible_s", "e2e_s", "decode_tps", "tpot_ms", "prefill_tps")
        },
        "totals": totals,
        "machine": telemetry.summarize_machine(machine or [], t0, t1),
        # One sample's slack on each side: the memory peak can land just after the last answer.
        "process": telemetry.summarize_process(process or [], t0 - PROCESS_SLACK_S, t1 + PROCESS_SLACK_S),
        "spec": spec,
        "cache_bytes": cache_bytes,
        "server": {k: (server or {}).get(k) for k in ("version", "model", "load_s", "workdir")},
        "requests": [
            {**{k: r.get(k) for k in REQUEST_FIELDS}, **{k: (r.get("usage") or {}).get(k) for k in USAGE_FIELDS}}
            for r in rows
        ],
    }


def _stats(values: list) -> dict:
    """n, mean, median, p10, p90, min and max of the non-None values (all None when there are none)."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None, "min": None, "max": None}

    def pct(p):
        return v[min(len(v) - 1, round(p * (len(v) - 1)))]

    return {
        "n": len(v),
        "mean": statistics.fmean(v),
        "median": statistics.median(v),
        "p10": pct(0.1),
        "p90": pct(0.9),
        "min": v[0],
        "max": v[-1],
    }


def write_summary(unit: Unit, summary: dict) -> None:
    """Write the summary to the unit folder and to its committed copy, after checking it holds no text.

    Raises:
        ValueError: A string longer than ``MAX_LABEL`` characters, or a key that names text.
    """
    check_no_text(summary)
    text = json.dumps(summary, indent=1, default=str) + "\n"
    (unit.dir / "summary.json").write_text(text)
    unit.summary_path.parent.mkdir(parents=True, exist_ok=True)
    unit.summary_path.write_text(text)


TEXT_KEYS = {"content", "reasoning", "messages", "prompt", "error", "prompt_preview", "request_last_user_preview"}
"""Keys that hold text and must never be in a committed summary."""


def check_no_text(obj, path: str = "") -> None:
    """Raise ValueError if ``obj`` holds a ``TEXT_KEYS`` key or a string longer than ``MAX_LABEL``."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in TEXT_KEYS and v not in (None, ""):
                raise ValueError(f"{path}/{k}: a text field")
            check_no_text(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_text(v, f"{path}[{i}]")
    elif isinstance(obj, str) and len(obj) > MAX_LABEL:
        raise ValueError(f"{path}: a {len(obj)}-character string")


# ---------------------------------------------------------------- status and estimates


def update_status(**fields) -> None:
    """Merge ``fields`` into ``runs/v2/status.json`` (written atomically), with ``updated`` set to now."""
    path = status_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        cur = json.loads(path.read_text())
    except (OSError, ValueError):
        cur = {}
    cur.update(fields, updated=time.time())
    tmp = path.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(cur, indent=1, default=str) + "\n")
    tmp.replace(path)


ESTIMATE_S = {"prefill": 110.0, "decode": 30.0, "agent": 240.0}
"""Seconds per unit before anything was measured (design doc, section 9). Replaced by measured times."""
SERVER_START_S = 60.0
"""Seconds to start, check and warm up a server, before measured times exist."""


def durations() -> dict[str, float]:
    """Measured unit durations so far, by unit key (from ``runs/v2/durations.json``)."""
    try:
        return json.loads((RUNS / "durations.json").read_text())
    except (OSError, ValueError):
        return {}


def _record_duration(unit: Unit, seconds: float) -> None:
    path = RUNS / "durations.json"
    d = durations()
    d[unit.key] = seconds
    path.write_text(json.dumps(d, indent=1) + "\n")


def estimate_s(unit: Unit, measured: dict[str, float] | None = None) -> float:
    """Expected seconds for a unit: the mean measured time of the same config and cell (any repetition),
    else of the config it's ``like`` (``servers.Config.like``), else of the same phase and cell (any config),
    else ``ESTIMATE_S``."""
    measured = durations() if measured is None else measured
    cfg = servers.CONFIGS.get(unit.config)
    same = []
    for name in (unit.config, cfg.like if cfg else None):
        if name and not same:
            same = [s for k, s in measured.items() if k.startswith(f"{name}/{unit.phase}/{unit.cell.name}/")]
    if not same:
        same = [s for k, s in measured.items() if k.split("/")[1:3] == [unit.phase, unit.cell.name]]
    return statistics.fmean(same) if same else ESTIMATE_S[unit.phase]


# ---------------------------------------------------------------- the notebook's table

TABLE_COLUMNS = (
    ("cell", "cell", "{}"),
    ("ok", "ok", "{}"),
    ("ttft_s", "TTFT s", "{:.2f}"),
    ("ttft_visible_s", "answer s", "{:.2f}"),
    ("decode_tps", "decode tok/s", "{:.1f}"),
    ("completion_tps", "total tok/s", "{:.1f}"),
    ("prefill_tps", "prefill tok/s", "{:.0f}"),
    ("tokens_per_step", "tok/step", "{:.2f}"),
    ("sys_w_mean", "system W", "{:.0f}"),
    ("gpu_temp_c_max", "GPU °C max", "{:.0f}"),
    ("footprint_gb", "server GB", "{:.1f}"),
)
"""The table's columns: summary row key, heading, format."""


def phase_table(config: str, phase: str, rep: int, cells: list[str] | None = None) -> list[dict]:
    """One row per finished unit of a phase, from the committed summaries. Medians per request.

    Keys: cell, ok (``"ok/measured"``), ttft_s, ttft_visible_s, decode_tps (medians), completion_tps and
    prefill_tps (totals for the unit), tokens_per_step (the runtime's speculation), sys_w_mean,
    gpu_temp_c_max, footprint_gb (the server's peak memory). Units not finished yet are left out.
    """
    rows = []
    for u in units(config, phase, rep, cells):
        if not u.summary_path.exists():
            continue
        s = json.loads(u.summary_path.read_text())
        spec = next((v for v in (s.get("spec") or {}).values() if isinstance(v, dict) and "tokens_per_step" in v), {})
        fp = ((s.get("process") or {}).get("server") or {}).get("footprint_bytes_max")
        rows.append(
            {
                "cell": u.cell.name,
                "ok": f"{s['counts']['ok']}/{s['counts']['measured']}",
                **{k: s["latency"][k]["median"] for k in ("ttft_s", "ttft_visible_s", "decode_tps")},
                "completion_tps": s["totals"].get("completion_tps"),
                "prefill_tps": s["totals"].get("prefill_tps"),
                "tokens_per_step": spec.get("tokens_per_step"),
                "sys_w_mean": s["machine"].get("sys_w_mean"),
                "gpu_temp_c_max": s["machine"].get("gpu_temp_c_max"),
                "footprint_gb": fp / 1e9 if fp else None,
            }
        )
    return rows


def format_table(rows: list[dict]) -> str:
    """``phase_table`` rows as a plain text table. Missing values show as ``-``."""
    if not rows:
        return "(no finished units)"
    cells = [[h for _, h, _ in TABLE_COLUMNS]]
    for r in rows:
        cells.append([f.format(r[k]) if r.get(k) is not None else "-" for k, _, f in TABLE_COLUMNS])
    widths = [max(len(row[i]) for row in cells) for i in range(len(TABLE_COLUMNS))]
    lines = [
        "  ".join(c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(row, widths, strict=True)))
        for row in cells
    ]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)
