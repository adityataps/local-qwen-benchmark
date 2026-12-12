"""Telemetry: what the machine and the runtime were doing while a unit ran (design doc, section 4).

While a unit's requests are sent, samplers run in background threads. Each writes one JSON object per line
(JSON Lines) to its own file in the unit's folder. Every row has ``t``, the sample time from
``time.time()``: the same clock as the request timings in ``client.Result``, so the two line up.

Samplers
--------
    ProcessSampler  Memory footprint and CPU use of named process trees, such as the test server.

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
        trees = {name: _tree(table, root) for name, root in self.roots.items()}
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
