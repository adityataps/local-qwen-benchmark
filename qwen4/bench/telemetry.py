"""Telemetry: what the machine and the runtime were doing while a unit ran (design doc, section 4).

While a unit's requests are sent, samplers run in background threads. Each writes one JSON object per line
(JSON Lines) to its own file in the unit's folder. Every row has ``t``, the sample time from
``time.time()``: the same clock as the request timings in ``client.Result``, so the two line up.

Samplers
--------
    MacmonSampler   The whole machine, from macmon: power, temperatures, GPU and CPU activity, memory,
                    disk, network and fans.
    ProcessSampler  Memory footprint and CPU use of named process trees, such as the test server.
    StatusPoller    The runtime's own status endpoint: requests running and waiting, batch size, memory,
                    and for MTPLX, per-request speculation counts.

Speculation stats
-----------------
After a cell, ``spec_stats`` sums each runtime's speculation counts over the cell's time window: from the
server log for oMLX and Ollama, and from the status poller's finished-request records for MTPLX. They're
summed per cell, not per request, because oMLX's and Ollama's log lines can't be matched to the requests
the client sent. That's sound because a cell is the only thing running on the test server.

Summaries
---------
``summarize_machine`` and ``summarize_process`` reduce a cell's macmon and process rows to a few numbers
(averages, peaks, energy) for the notebooks and the dashboard. The rows themselves are kept too.

Telemetry must never stop a run: a sample that fails is written as a row with an ``error`` key, and
sampling carries on.

Privacy
-------
Runtime status endpoints and logs can contain prompt text (MTPLX's snapshot includes prompt previews), so
nothing here copies a whole response or log line. Each source keeps only a fixed list of numeric fields.

Why footprint, not RSS
----------------------
On Apple silicon, the memory MLX allocates for model weights and caches is shared between CPU and GPU, and
``ps`` leaves most of it out of RSS: the production oMLX server shows 0.7 GB of RSS but a 22 GB footprint.
``ProcessSampler`` reads ``phys_footprint`` with macOS's ``footprint`` tool instead.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path


class Sampler:
    """A background thread that calls ``sample()`` every ``interval_s`` seconds and writes each row.

    Use it as a context manager, so it stops even if the unit fails::

        with ProcessSampler(unit / "process.jsonl", {"server": pid}):
            ...  # send the unit's requests

    Subclasses implement ``sample``. Rows are appended, so a resumed unit adds to its earlier file.

    Args:
        path: The JSON Lines file to append rows to. Its folder is created if needed.
        interval_s: Seconds between samples. Samples keep to a fixed schedule, so a slow sample doesn't
            make the following ones drift.

    Attributes:
        rows: How many rows have been written.
    """

    def __init__(self, path: str | Path, interval_s: float = 1.0):
        self.path = Path(path)
        self.interval_s = interval_s
        self.rows = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._f = None

    def sample(self) -> dict | None:
        """Take one sample. Returns the row's fields (``t`` is added), or None to write nothing."""
        raise NotImplementedError

    def start(self) -> Sampler:
        """Open the file and start sampling. Returns self."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a")
        self._thread = threading.Thread(target=self._run, daemon=True, name=type(self).__name__)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop sampling, wait for the current sample to finish, and close the file."""
        self._stop.set()
        if self._thread:
            self._thread.join()
        if self._f:
            self._f.close()

    def __enter__(self) -> Sampler:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _run(self) -> None:
        """The thread's loop: sample, write, wait until the next scheduled time."""
        next_t = time.monotonic()
        while not self._stop.is_set():
            t = time.time()
            try:
                row = self.sample()
            except Exception as e:  # noqa: BLE001 - telemetry must never stop a run
                row = {"error": f"{type(e).__name__}: {e}"[:300]}
            if row is not None:
                self._write({"t": t, **row})
            next_t += self.interval_s
            self._stop.wait(max(0.0, next_t - time.monotonic()))

    def _write(self, row: dict) -> None:
        """Append one row and flush it, so a crash loses nothing already sampled."""
        with self._lock:
            self._f.write(json.dumps(row) + "\n")
            self._f.flush()
            self.rows += 1


# ---------------------------------------------------------------- the machine (macmon)


class MacmonSampler(Sampler):
    """The whole machine, sampled by macmon (installed with Homebrew; it needs no sudo).

    Runs ``macmon pipe -i <ms>``, which prints one JSON sample per interval, each an average over that
    interval. Each line is reduced to ``macmon_fields`` and written with ``t`` set to when it arrived.

    If macmon can't start or exits early, one row with an ``error`` key is written and the sampler stops
    quietly; the unit carries on without it.

    Args:
        path: The JSON Lines file to append rows to.
        interval_s: Seconds per sample, at least 0.1.
        command: The command to run instead of macmon. For tests.
    """

    def __init__(self, path: str | Path, interval_s: float = 1.0, command: list[str] | None = None):
        super().__init__(path, interval_s)
        self.command = command or ["macmon", "pipe", "-i", str(max(100, round(interval_s * 1000)))]
        self._proc: subprocess.Popen | None = None

    def start(self) -> MacmonSampler:
        try:
            self._proc = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as e:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps({"t": time.time(), "error": f"macmon did not start: {e}"}) + "\n")
            return self
        return super().start()

    def stop(self) -> None:
        self._stop.set()  # first, so the reader doesn't report the exit below as macmon failing
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        super().stop()
        if self._proc and self._proc.stdout:
            self._proc.stdout.close()

    def _run(self) -> None:
        """Read macmon's lines until it exits or the sampler stops."""
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            t = time.time()
            try:
                self._write({"t": t, **macmon_fields(json.loads(line))})
            except Exception as e:  # noqa: BLE001
                self._write({"t": t, "error": f"{type(e).__name__}: {e}"[:300]})
        if not self._stop.is_set():
            self._write({"t": time.time(), "error": f"macmon exited with code {self._proc.wait()}"})


def macmon_fields(d: dict) -> dict:
    """The fields kept from one macmon sample, with flat names.

    Power is in watts. ``all_power`` is the chip (CPU + GPU + Neural Engine + RAM, as macmon measures it);
    ``sys_power`` is the whole machine, from the power controller. Temperatures are in °C; macmon reports
    None for one it can't read (the GPU's, when the GPU has been idle). Ratios are 0-1. Memory is in
    bytes. Disk and network are bytes per second. Per-core CPU activity is a list in core order.
    """
    mem = d.get("memory") or {}
    temp = d.get("temp") or {}
    out = {k: d.get(k) for k in _MACMON_KEYS}
    out.update(
        cpu_temp_c=temp.get("cpu_temp_avg"),
        gpu_temp_c=temp.get("gpu_temp_avg"),
        ram_used_bytes=mem.get("ram_usage"),
        swap_used_bytes=mem.get("swap_usage"),
        memory_pressure_pct=mem.get("pressure_percent"),
        memory_pressure_level=mem.get("pressure_level"),
        ecpu_core_active=[c.get("active_ratio") for c in d.get("ecpu_cores") or []],
        pcpu_core_active=[c.get("active_ratio") for c in d.get("pcpu_cores") or []],
        fan_rpm=[f.get("rpm") for f in d.get("fans") or []],
    )
    return out


_MACMON_KEYS = (
    "all_power",
    "sys_power",
    "cpu_power",
    "gpu_power",
    "ane_power",
    "ram_power",
    "gpu_ram_power",
    "gpu_active_ratio",
    "gpu_freq_mhz",
    "gpu_mem_in_use",
    "gpu_mem_alloc",
    "cpu_active_ratio",
    "ecpu_active_ratio",
    "pcpu_active_ratio",
    "ecpu_freq_mhz",
    "pcpu_freq_mhz",
    "disk_read",
    "disk_write",
    "net_in",
    "net_out",
)
"""Top-level macmon fields kept as they are."""


# ---------------------------------------------------------------- processes


class ProcessSampler(Sampler):
    """Memory footprint and CPU use of named process trees.

    Each name stands for a process and all its descendants. That matters for Ollama, whose model lives in a
    runner subprocess that ``ollama serve`` starts, and is harmless for the others.

    Each row has one entry per name::

        {"t": ..., "server": {"pids": 2, "footprint_bytes": 23236143160, "cpu_cores": 1.43}}

    pids: How many processes the tree had.
    footprint_bytes: The sum of ``phys_footprint`` over the tree: the memory the processes really use,
        including the memory MLX shares with the GPU.
    cpu_cores: CPU time the tree used since the previous sample, divided by the wall time between them.
        1.0 means one core fully busy. None in the first row, which has nothing to compare with.

    A name whose root process is gone gets ``{"pids": 0}``.

    When one name's tree contains another name's root, that subtree counts only under its own name. A unit
    samples ``{"server": ..., "client": <the notebook kernel>}``, and the kernel started the server, so
    without this the client's numbers would include the whole server.

    Args:
        path: The JSON Lines file to append rows to.
        roots: Names and their root process ids, for example ``{"server": 7991, "dashboard": 8123}``.
        interval_s: Seconds between samples. One sample takes about 0.05 s per process.
    """

    def __init__(self, path: str | Path, roots: dict[str, int], interval_s: float = 1.0):
        super().__init__(path, interval_s)
        self.roots = dict(roots)
        self._prev_wall: float | None = None
        self._prev_cpu: dict[int, float] = {}

    def sample(self) -> dict:
        table = _ps_table()
        wall = time.monotonic()
        trees = _split_trees(table, self.roots)
        all_pids = sorted({p for pids in trees.values() for p in pids})
        footprints = _footprints(all_pids) if all_pids else {}
        row = {}
        for name, pids in trees.items():
            if not pids:
                row[name] = {"pids": 0}
                continue
            cpu = None
            if self._prev_wall is not None:
                # A process new since the last sample counts in full; one that exited drops out.
                used = sum(table[p][1] - self._prev_cpu.get(p, 0.0) for p in pids)
                cpu = max(0.0, used) / (wall - self._prev_wall)
            row[name] = {
                "pids": len(pids),
                "footprint_bytes": sum(footprints.get(p, 0) for p in pids),
                "cpu_cores": cpu,
            }
        self._prev_wall = wall
        self._prev_cpu = {p: table[p][1] for pids in trees.values() for p in pids}
        return row


def _ps_table() -> dict[int, tuple[int, float]]:
    """Every process's parent and cumulative CPU time: ``{pid: (ppid, cpu_seconds)}``."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,time="], capture_output=True, text=True, check=True).stdout
    table = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            table[int(parts[0])] = (int(parts[1]), _cpu_seconds(parts[2]))
    return table


def _cpu_seconds(s: str) -> float:
    """Parse ``ps``'s CPU time into seconds.

    macOS prints minutes and seconds (``392:11.32``); other forms are hours first (``1:02:03.45``) and an
    optional day count (``2-01:02:03``).
    """
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    total = 0.0
    for part in s.split(":"):
        total = total * 60 + float(part)
    return days * 86400 + total


def _split_trees(table: dict[int, tuple[int, float]], roots: dict[str, int]) -> dict[str, list[int]]:
    """Each name's tree (``_tree``), minus any subtree that belongs to another name's root inside it."""
    trees = {name: _tree(table, root) for name, root in roots.items()}
    out = {}
    for name, pids in trees.items():
        inside = set(pids)
        nested = [o for o, r in roots.items() if o != name and r in inside and r != roots[name]]
        drop = {p for o in nested for p in trees[o]}
        out[name] = [p for p in pids if p not in drop]
    return out


def _tree(table: dict[int, tuple[int, float]], root: int) -> list[int]:
    """The root process and all its descendants that are in ``table``, or [] if the root is gone."""
    if root not in table:
        return []
    children: dict[int, list[int]] = {}
    for pid, (ppid, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo.extend(children.get(pid, []))
    return out


_FOOTPRINT_RE = re.compile(r"\[(\d+)\]: \S+\s+Footprint: (\d+) B")


def _footprints(pids: list[int]) -> dict[int, int]:
    """``phys_footprint`` in bytes for each process, from one run of macOS's ``footprint`` tool.

    Processes that exited before the tool read them are left out.
    """
    args = ["footprint", "-f", "bytes"]
    for p in pids:
        args += ["-p", str(p)]
    out = subprocess.run(args, capture_output=True, text=True).stdout
    return _parse_footprint(out)


def _parse_footprint(text: str) -> dict[int, int]:
    """Read ``{pid: bytes}`` from ``footprint -f bytes`` output: one header line per process, such as
    ``Python [7991]: 64-bit    Footprint: 23236143160 B (16384 bytes per page)``."""
    return {int(m.group(1)): int(m.group(2)) for m in _FOOTPRINT_RE.finditer(text)}


# ---------------------------------------------------------------- runtime status endpoints


class StatusPoller(Sampler):
    """Poll a runtime's status endpoint and keep a fixed set of its numbers.

    Use ``StatusPoller.for_runtime`` to get the right endpoint and fields for a runtime:

        mtplx   ``/v1/mtplx/snapshot`` every second, through ``mtplx_fields``.
        omlx    ``/api/status`` every second, through ``omlx_fields``.
        ollama  ``/api/ps`` every 5 seconds, through ``ollama_fields``.

    A failed poll is written as an error row, like any other failed sample.

    Args:
        path: The JSON Lines file to append rows to.
        url: The full URL to GET.
        extract: Turns the parsed JSON into the row's fields. It must keep only numbers and short fixed
            labels, never text from requests.
        interval_s: Seconds between polls.
        timeout_s: How long one poll may take.
    """

    def __init__(
        self,
        path: str | Path,
        url: str,
        extract: Callable[[dict], dict],
        interval_s: float = 1.0,
        timeout_s: float = 5.0,
    ):
        super().__init__(path, interval_s)
        self.url = url
        self.extract = extract
        self.timeout_s = timeout_s

    @classmethod
    def for_runtime(cls, kind: str, base_url: str, path: str | Path) -> StatusPoller:
        """The poller for a runtime kind (``"omlx"``, ``"mtplx"`` or ``"ollama"``) at ``base_url``."""
        base = base_url.rstrip("/")
        if kind == "mtplx":
            return cls(path, base + "/v1/mtplx/snapshot", MtplxFields())
        if kind == "omlx":
            return cls(path, base + "/api/status", omlx_fields)
        if kind == "ollama":
            return cls(path, base + "/api/ps", ollama_fields, interval_s=5.0)
        raise ValueError(kind)

    def sample(self) -> dict:
        req = urllib.request.Request(self.url, headers={"Authorization": "Bearer bench"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return self.extract(json.loads(resp.read()))


class MtplxFields:
    """Extract the kept numbers from MTPLX's ``/v1/mtplx/snapshot``.

    The snapshot is large (tens of KB) and holds prompt previews, so only these parts are kept:

        active_requests, memory_pressure_level, system_available_bytes
        mem          MTPLX's memory accounting: weights, caches, session bank, footprint (bytes).
        scheduler    The mode, and the batching scheduler's queue counts and running totals, including
                     ``mean_batch_size`` and ``aggregate_decode_tok_s``.
        slots        One entry per active request: its phase (``prefill`` or ``decoding``), verify width,
                     and tokens done.
        finished     Requests that finished since the last poll, from the snapshot's ``recent`` list, each
                     reduced to ``MTPLX_REQUEST_KEYS``: token counts, verify steps, accepted and rejected
                     drafts, speeds and energy. A request appears once, in the first poll that saw it.

    It's a class rather than a function because it remembers which requests it has already reported.
    """

    def __init__(self):
        self._seen: set[str] = set()

    def __call__(self, snap: dict) -> dict:
        v3 = (snap.get("scheduler") or {}).get("v3_scheduler") or {}
        finished = []
        for rec in snap.get("recent") or []:
            rid = rec.get("request_id")
            if rid and rid not in self._seen:
                self._seen.add(rid)
                finished.append({k: _safe(rec.get(k)) for k in MTPLX_REQUEST_KEYS})
        return {
            "active_requests": snap.get("active_requests"),
            "memory_pressure_level": snap.get("memory_pressure_level"),
            "system_available_bytes": snap.get("system_available_bytes"),
            "mem": _numbers(snap.get("mem")),
            "scheduler": {
                "mode": _label((snap.get("scheduler") or {}).get("mode")),
                **{k: v3.get(k) for k in _MTPLX_QUEUE_KEYS},
                "stats": _numbers(v3.get("stats")),
            },
            "slots": [
                {
                    "phase": _label(sl.get("phase")),
                    "verify_width": sl.get("verify_width"),
                    "prompt_len": sl.get("prompt_len"),
                    "prompt_tokens_done": sl.get("prompt_tokens_done"),
                    "tokens_generated": sl.get("tokens_generated"),
                }
                for sl in v3.get("active_slots") or []
            ],
            "finished": finished,
        }


_MTPLX_QUEUE_KEYS = ("waiting", "prefix_waiting", "active", "prefill", "decode_ready", "reserved_bytes")

MTPLX_REQUEST_KEYS = (
    "request_id",
    "completed_at_s",
    "finish_reason",
    "cache_source",
    "prompt_tokens",
    "cached_tokens",
    "new_prefill_tokens",
    "completion_tokens",
    "verify_calls",
    "accepted_drafts",
    "rejected_drafts",
    "drafted_tokens",
    "bonus_tokens",
    "correction_tokens",
    "accepted_by_depth",
    "drafted_by_depth",
    "mtp_depth",
    "prefill_tok_s",
    "decode_tok_s",
    "prompt_eval_time_s",
    "decode_elapsed_s",
    "request_elapsed_s",
    "energy_joules",
    "gpu_power_w",
    "gpu_temp_avg_c",
)
"""The fields kept from each of MTPLX's finished-request records. ``request_id`` is MTPLX's own random
id (``chatcmpl-...``), the same one its stream sends back."""


def omlx_fields(status: dict) -> dict:
    """Keep the numbers from oMLX's ``/api/status``: active and waiting requests, model memory, uptime and
    its token counters. Every value that isn't a number is dropped."""
    return _numbers(status)


def ollama_fields(ps: dict) -> dict:
    """Keep, for each loaded model in Ollama's ``/api/ps``, its name, total size, size in GPU memory and
    context length."""
    return {
        "models": [
            {
                "name": _label(m.get("name")),
                "size": m.get("size"),
                "size_vram": m.get("size_vram"),
                "context_length": m.get("context_length"),
            }
            for m in ps.get("models") or []
        ]
    }


def _numbers(d: dict | None) -> dict:
    """The entries of ``d`` whose values are numbers, booleans or None. Nested values are dropped."""
    return {k: v for k, v in (d or {}).items() if v is None or isinstance(v, (int, float))}


def _safe(v):
    """A value as it may be stored: numbers and None as they are, lists of numbers as they are, short
    labels (finish reasons, cache sources, ids) as they are, and anything else dropped (None)."""
    if v is None or isinstance(v, (int, float)):
        return v
    if isinstance(v, list) and all(x is None or isinstance(x, (int, float)) for x in v):
        return v
    return _label(v)


def _label(v):
    """A short label (at most 64 characters, no spaces), or None for anything else."""
    return v if isinstance(v, str) and len(v) <= 64 and " " not in v else None


# ---------------------------------------------------------------- speculation stats


def spec_stats(kind: str, t0: float, t1: float, log: str | Path | None = None, log_offset: int = 0, status=None):
    """Sum a runtime's speculation counts over the time window ``[t0, t1]``.

    Every path through a runtime's speculation is reported in the same shape (see ``_spec``):

        requests         How many finished requests the counts cover.
        tokens           Tokens generated.
        steps            Forward passes of the main model that produced them (verify steps; for plain
                         decoding, one per token).
        accepted         Draft tokens the model accepted.
        drafted          Draft tokens proposed, where the runtime reports it.
        tokens_per_step  tokens / steps: the common measure across runtimes. 1.0 means speculation saved
                         nothing; 2.0 means each forward pass produced two tokens on average.
        accept_rate      accepted / drafted, where drafted is known. Each runtime defines a draft a little
                         differently, so compare tokens_per_step across runtimes, not this.

    The runtimes differ by at most one step per request in whether the first token, which comes from the
    prompt's forward pass, counts as a step. For replies of hundreds of tokens that's well under 1%.

    Args:
        kind: ``"omlx"``, ``"mtplx"`` or ``"ollama"``.
        t0, t1: The window, in ``time.time()`` seconds: from the cell's first measured send to its last
            measured answer. Log lines are written as a request finishes, so the window is extended by
            ``LOG_SLACK_S`` at the end.
        log: The server's log file (oMLX and Ollama).
        log_offset: Where in the log to start reading, in bytes: the log's size when the unit started, so
            a long log isn't read from the beginning for every cell.
        status: The status poller's rows (MTPLX), as read from its JSON Lines file.

    Returns:
        oMLX: ``{"omlx": ..., "batch_parked": n, "batch_activated": n, "vlm_mtp_lines": n}``. See
        ``_omlx_spec``. MTPLX: ``{"mtplx": ...}``. Ollama: ``{"ollama": ...}``.
    """
    if kind == "omlx":
        return _omlx_spec(_log_lines(log, log_offset), t0, t1 + LOG_SLACK_S)
    if kind == "ollama":
        return _ollama_spec(_log_lines(log, log_offset), t0, t1 + LOG_SLACK_S)
    if kind == "mtplx":
        return _mtplx_spec(status or [], t0, t1 + LOG_SLACK_S)
    raise ValueError(kind)


LOG_SLACK_S = 2.0
"""Seconds added to the end of a cell's window when matching log lines and finished-request records."""

_OMLX_TIME = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) ")
_OMLX_MTP = re.compile(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+) .*?accept=(\d+)/(\d+)")
_OLLAMA_TIME = re.compile(r"^time=(\S+) ")
_OLLAMA_SPEC = re.compile(r'msg="speculative decode stats" iterations=(\d+) drafted=(\d+) accepted=(\d+)')


def _omlx_spec(lines, t0, t1) -> dict:
    """oMLX's per-request ``MTP[uid] finish=... tokens=N cycles=C ... accept=A/D`` lines, plus batch events.

    Every speculative config writes these lines. Lightning MTP drafts with the model's MTP head; DFlash
    (``omlx-dflash``) swaps in the DFlash2 block drafter as the draft source on the same batched verify path
    (``omlx/speculative/dflash``, 0.8.6rc1), so both batch, and both are counted under ``omlx``. With
    speculation off there are no such lines.

    Batch events (multi-row speculation, counted in the window):
        batch_activated  Speculation was turned on for a batch of several requests.
        batch_parked     oMLX's cost controller measured speculation as slower than plain decoding for a
                         batch and switched that batch to plain decoding for a cooldown. Many parks mean
                         speculation helped little at that concurrency.
        vlm_mtp_lines    ``vlm_mtp stats:`` and ``vlm_mtp routing`` lines from oMLX's separate ``vlm_mtp``
                         path, a single-request assistant drafter for Gemma 4 that Qwen4 doesn't use. (Its
                         startup lines, from modules named ``mlx_vlm_mtp``, aren't counted.) Should stay 0;
                         anything else means a config
                         isn't what we think it is.

    Times are local, without a zone.
    """
    st = _spec()
    out = {"batch_parked": 0, "batch_activated": 0, "vlm_mtp_lines": 0}
    for line in lines:
        m = _OMLX_TIME.match(line)
        if not m or not t0 <= datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp() <= t1:
            continue
        if m := _OMLX_MTP.search(line):
            tokens, cycles, acc, drafted = map(int, m.groups())
            _add_spec(st, tokens, cycles, acc, drafted)
        elif "Lightning MTP batch parked" in line:
            out["batch_parked"] += 1
        elif "Lightning MTP batch activated" in line:
            out["batch_activated"] += 1
        elif "vlm_mtp stats:" in line or "vlm_mtp routing" in line:
            out["vlm_mtp_lines"] += 1
    return {"omlx": _finish_spec(st), **out}


def _ollama_spec(lines, t0, t1) -> dict:
    """Ollama's per-request ``speculative decode stats`` lines. Each iteration is one forward pass and
    yields one token plus its accepted drafts, so tokens = iterations + accepted."""
    st = _spec()
    for line in lines:
        m = _OLLAMA_TIME.match(line)
        if not m or not t0 <= datetime.fromisoformat(m.group(1)).timestamp() <= t1:
            continue
        if m := _OLLAMA_SPEC.search(line):
            iterations, drafted, acc = map(int, m.groups())
            _add_spec(st, iterations + acc, iterations, acc, drafted)
    return {"ollama": _finish_spec(st)}


def _mtplx_spec(status_rows, t0, t1) -> dict:
    """MTPLX's finished-request records from the status poller. Each verify call yields one token plus its
    accepted drafts; ``completion_tokens`` is their sum.

    Drafted is MTPLX's ``drafted_tokens`` when it's above 0, else accepted + rejected when there were
    rejections, else unknown. (With MTPLX's DFlash drafter, the probe saw 128 accepted, 0 rejected and 0
    drafted, which would otherwise read as a 100% acceptance rate.)"""
    st = _spec()
    for row in status_rows:
        for rec in row.get("finished") or []:
            if not t0 <= (rec.get("completed_at_s") or 0) <= t1:
                continue
            acc = rec.get("accepted_drafts") or 0
            rejected = rec.get("rejected_drafts") or 0
            drafted = rec.get("drafted_tokens") or (acc + rejected if rejected else None)
            _add_spec(st, rec.get("completion_tokens") or 0, rec.get("verify_calls") or 0, acc, drafted)
    return {"mtplx": _finish_spec(st)}


def _spec() -> dict:
    """An empty set of counts."""
    return {"requests": 0, "tokens": 0, "steps": 0, "accepted": 0, "drafted": 0}


def _add_spec(st: dict, tokens: int, steps: int, accepted: int, drafted: int | None) -> None:
    """Add one request's counts. ``drafted`` None means the runtime didn't report it."""
    st["requests"] += 1
    st["tokens"] += tokens
    st["steps"] += steps
    st["accepted"] += accepted
    if drafted is None:
        st["drafted_unknown"] = True
    else:
        st["drafted"] += drafted


def _finish_spec(st: dict) -> dict:
    """Add the two ratios; None where they can't be computed."""
    unknown = st.pop("drafted_unknown", False)
    if unknown:
        st["drafted"] = None
    st["tokens_per_step"] = st["tokens"] / st["steps"] if st["steps"] else None
    st["accept_rate"] = st["accepted"] / st["drafted"] if st["drafted"] else None
    return st


def _log_lines(path: str | Path | None, offset: int):
    """The log's lines from ``offset`` bytes on, decoded leniently. Nothing if there's no log."""
    if not path or not Path(path).exists():
        return
    with open(path, "rb") as f:
        f.seek(offset)
        for raw in f:
            yield raw.decode("utf-8", "replace")


# ---------------------------------------------------------------- summaries


def read_jsonl(path: str | Path) -> list[dict]:
    """All rows of a JSON Lines file, skipping a last line cut short by a crash. [] if there's no file."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def summarize_machine(rows: list[dict], t0: float, t1: float) -> dict:
    """Summarize macmon rows (``MacmonSampler``) whose time is in ``[t0, t1]``.

    Returns:
        samples: Rows used. Error rows are skipped.
        <x>_w_mean, <x>_w_max: Mean and peak power in watts, for ``sys`` (whole machine), ``chip``, ``gpu``,
            ``cpu`` and ``ram``.
        sys_energy_j, chip_energy_j: Energy in joules: mean power times the window's length. Divide by the
            cell's tokens for joules per token.
        cpu_temp_c_max, gpu_temp_c_max: Peak temperatures, or None if never read.
        gpu_active_mean: Mean GPU activity, 0-1.
        ram_used_bytes_max, swap_used_bytes_max, memory_pressure_pct_max: Peaks.
        fan_rpm_max: The fastest fan's peak speed.
    """
    rs = [r for r in rows if "error" not in r and t0 <= r.get("t", 0) <= t1]
    out: dict = {"samples": len(rs)}
    for name, key in (
        ("sys", "sys_power"),
        ("chip", "all_power"),
        ("gpu", "gpu_power"),
        ("cpu", "cpu_power"),
        ("ram", "ram_power"),
    ):
        vals = _vals(rs, key)
        out[f"{name}_w_mean"] = sum(vals) / len(vals) if vals else None
        out[f"{name}_w_max"] = max(vals) if vals else None
    for name in ("sys", "chip"):
        mean = out[f"{name}_w_mean"]
        out[f"{name}_energy_j"] = mean * (t1 - t0) if mean is not None else None
    for key in ("cpu_temp_c", "gpu_temp_c", "ram_used_bytes", "swap_used_bytes", "memory_pressure_pct"):
        vals = _vals(rs, key)
        out[f"{key}_max"] = max(vals) if vals else None
    gpu = _vals(rs, "gpu_active_ratio")
    out["gpu_active_mean"] = sum(gpu) / len(gpu) if gpu else None
    fans = [max(r["fan_rpm"]) for r in rs if r.get("fan_rpm")]
    out["fan_rpm_max"] = max(fans) if fans else None
    return out


def summarize_process(rows: list[dict], t0: float, t1: float) -> dict:
    """Summarize process rows (``ProcessSampler``) whose time is in ``[t0, t1]``, per name.

    Returns:
        ``{name: {"footprint_bytes_max": ..., "cpu_cores_mean": ..., "cpu_cores_max": ...}}``. Values are
        None for a name that was never running.
    """
    rs = [r for r in rows if "error" not in r and t0 <= r.get("t", 0) <= t1]
    names = sorted({k for r in rs for k in r if k != "t"})
    out = {}
    for name in names:
        entries = [r[name] for r in rs if isinstance(r.get(name), dict)]
        fp = _vals(entries, "footprint_bytes")
        cpu = _vals(entries, "cpu_cores")
        out[name] = {
            "footprint_bytes_max": max(fp) if fp else None,
            "cpu_cores_mean": sum(cpu) / len(cpu) if cpu else None,
            "cpu_cores_max": max(cpu) if cpu else None,
        }
    return out


def _vals(rows: list[dict], key: str) -> list[float]:
    """The non-None values of ``key`` across rows."""
    return [r[key] for r in rows if r.get(key) is not None]


# ---------------------------------------------------------------- disk


def dir_bytes(path: str | Path) -> int | None:
    """Disk space used by a folder and everything in it, in bytes, or None if the folder doesn't exist.

    Counts allocated blocks, like ``du``, so sparse and partly written files count as what they take on
    disk. Used for runtime cache folders before and after each unit. Symbolic links are not followed.
    """
    path = Path(path)
    if not path.exists():
        return None
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_blocks * 512
            except FileNotFoundError:  # deleted while we walked
                pass
    return total
