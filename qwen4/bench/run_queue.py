"""The run queue: execute notebooks one after another, resumably (design doc, section 5).

    uv run --group notebooks python -m bench.run_queue              run bench/queue.txt   (from qwen4/)
    uv run python -m bench.run_queue --dry-run                      list and check, run nothing
    uv run python -m bench.run_queue --write-queue                  write the default bench/queue.txt

The queue file has one notebook run per line, in order. ``#`` starts a comment::

    notebooks/omlx-lmtp/decode.ipynb rep=1
    notebooks/omlx-lmtp/agent.ipynb rep=1 cells=openclaw-c2-off      (only these cells: the smoke run)

The notebook's folder names the config and its file name the phase. Each line runs as
``jupyter nbconvert --execute``, with ``BENCH_REP``, ``BENCH_CELLS`` and ``BENCH_QUIET_PRODUCTION`` in its
environment; the notebook passes them to ``units.run_phase``. The executed copy, with its outputs, is saved as
``notebooks/<config>/out/<phase>-r<rep>.ipynb``.

Behavior:
    Resume     A line whose units are all done is skipped, so running the queue again continues where it
               stopped. The queue file can be edited between runs.
    Stop       ``touch runs/v2/STOP``: the current notebook stops before its next unit, then the queue
               exits. Remove the file to run again.
    Failures   A notebook that fails is recorded in the status and the queue moves on to the next line. After
               ``MAX_FAILURES_IN_A_ROW`` failures in a row it exits, since something shared is wrong (most
               often: production is up, so every server refuses to start).
    Status     ``runs/v2/status.json``: the current line, lines and units done out of the total, elapsed time,
               an estimate of the time left, and failures.

Production must be down first (``ops/ops.sh down <hours>`` with enough hours, then ``ops/ops.sh hold``), or
every server refuses to start. ``--allow-production`` lifts that check, for the smoke run only.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from bench import servers, units, workloads

QWEN4 = Path(__file__).resolve().parents[1]
QUEUE = QWEN4 / "bench/queue.txt"
NOTEBOOKS = QWEN4 / "notebooks"
MAX_FAILURES_IN_A_ROW = 2


@dataclass(frozen=True)
class Entry:
    """One line of the queue: one notebook run.

    Attributes:
        notebook: The notebook, relative to qwen4/, such as ``notebooks/omlx-lmtp/decode.ipynb``.
        rep: The repetition (0 for the smoke run).
        cells: Only these cell names, or None for all of the phase's cells.
    """

    notebook: str
    rep: int
    cells: tuple[str, ...] | None = None

    @property
    def config(self) -> str:
        """The config: the notebook's folder name."""
        return Path(self.notebook).parent.name

    @property
    def phase(self) -> str:
        """The phase: the notebook's file name without ``.ipynb``."""
        return Path(self.notebook).stem

    @property
    def name(self) -> str:
        """``<config>/<phase>/r<rep>``, for status and messages."""
        return f"{self.config}/{self.phase}/r{self.rep}"

    def units(self) -> list[units.Unit]:
        """The units this line runs."""
        return units.units(self.config, self.phase, self.rep, list(self.cells) if self.cells else None)

    def line(self) -> str:
        """The entry as a queue file line."""
        extra = f" cells={','.join(self.cells)}" if self.cells else ""
        return f"{self.notebook} rep={self.rep}{extra}"


def parse(text: str) -> list[Entry]:
    """Parse a queue file's text.

    Raises:
        ValueError: A line without ``rep=``, an unknown option, an unknown config or phase, or an unknown
            cell. The message names the line number.
    """
    out = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        nb, *opts = line.split()
        kv = {}
        for o in opts:
            k, sep, v = o.partition("=")
            if not sep or k not in ("rep", "cells"):
                raise ValueError(f"line {n}: unknown option {o!r}")
            kv[k] = v
        if "rep" not in kv:
            raise ValueError(f"line {n}: missing rep=")
        e = Entry(nb, int(kv["rep"]), tuple(kv["cells"].split(",")) if kv.get("cells") else None)
        if e.phase not in units.PHASES:
            raise ValueError(f"line {n}: {nb}: the file name must be a phase, one of {units.PHASES}")
        try:
            e.units()
        except ValueError as err:
            raise ValueError(f"line {n}: {err}") from err
        out.append(e)
    return out


DROPPED = {
    "mtplx-off": (
        "dropped 2026-12-12: in the smoke run its hermes-c4-high cell reached 100 GB server memory and 91% "
        "memory pressure, and swap grew by ~5 GB. Sustained swapping would skew every later unit. omlx-off "
        "stays as the speculation-off baseline (54 GB, 40% pressure, no new swap)."
    ),
}
"""Configs left out of the full run, with the reason. They keep their notebooks and can still be queued."""


def default_queue() -> list[Entry]:
    """The full run's order: repetition 1 of every config, then 2, then 3 (design doc, section 5).

    Within a repetition each config's phases run back to back. The 0.8.5 spot check runs at the end of
    repetition 1 only. Configs in ``DROPPED`` are left out.
    """
    return [
        Entry(f"notebooks/{config}/{phase}.ipynb", rep)
        for rep in units.REPETITIONS
        for config in servers.CONFIGS
        if config not in DROPPED and rep in units.reps_for(config)
        for phase in units.phases_for(config)
    ]


def write_queue(path: Path = QUEUE) -> None:
    """Write ``default_queue()`` to ``path``, with a header comment."""
    head = "# The full run, in order. One notebook run per line. See bench/run_queue.py.\n"
    head += "".join(f"# Left out: {c}, {why}\n" for c, why in DROPPED.items())
    path.write_text(head + "".join(e.line() + "\n" for e in default_queue()))


# ---------------------------------------------------------------- estimates and the dry run


def remaining_s(entries: list[Entry], measured: dict[str, float] | None = None) -> float:
    """Seconds left for ``entries``: unfinished units' estimates plus a server start per unfinished line."""
    measured = units.durations() if measured is None else measured
    total = 0.0
    for e in entries:
        todo = [u for u in e.units() if not u.done]
        if todo:
            total += units.SERVER_START_S + sum(units.estimate_s(u, measured) for u in todo)
    return total


def ollama_manifest(tag: str) -> Path:
    """Where Ollama's store keeps a library model's manifest, such as ``qwen4:35b-a3b``'s."""
    model, _, version = tag.partition(":")
    return servers.OLLAMA_STORE / "manifests/registry.ollama.ai/library" / model / (version or "latest")


def problems(entries: list[Entry]) -> list[str]:
    """What would stop the queue: missing inputs, notebooks, runtimes or weights. Empty if none."""
    out = list(workloads.check_inputs())
    for e in entries:
        if not (QWEN4 / e.notebook).exists():
            out.append(f"missing notebook {e.notebook}")
    for name in sorted({e.config for e in entries}):
        spec = servers.launch_spec(servers.CONFIGS[name], Path("/nonexistent"))
        paths = [Path(spec.argv[0]), *spec.links.values()]
        cfg = servers.CONFIGS[name]
        if cfg.kind == "mtplx":
            paths.append(servers.MTPLX_MODEL_DIR)
        if cfg.kind == "ollama":
            paths.append(ollama_manifest(cfg.model))
        elif cfg.speculation == "dflash":  # Ollama's DFlash2 drafter is inside its model
            paths.append(servers.DRAFTER_DIR)
        out += [f"{name}: missing {p}" for p in paths if not p.exists()]
    return sorted(set(out))


def dry_run(entries: list[Entry], out=sys.stdout) -> list[str]:
    """Print every line with its units, how many are done, and the time estimate; then the checks.

    Runs nothing. Returns the problems found (as ``problems``).
    """
    measured = units.durations()
    total_units = done_units = 0
    for i, e in enumerate(entries, 1):
        us = e.units()
        done = sum(u.done for u in us)
        total_units += len(us)
        done_units += done
        left = remaining_s([e], measured)
        cells = f" cells={','.join(e.cells)}" if e.cells else ""
        print(
            f"{i:3d}. {e.name:<28} {done:2d}/{len(us):<2d} done  ~{left / 60:5.1f} min  {e.notebook}{cells}", file=out
        )
    found = problems(entries)
    left = remaining_s(entries, measured)
    print(
        f"\n{len(entries)} notebook runs, {done_units}/{total_units} units done, about {left / 3600:.1f} h left",
        file=out,
    )
    print(
        "estimates: " + ("measured where available" if measured else "design doc section 9 (nothing measured yet)"),
        file=out,
    )
    print("problems:" if found else "no problems found", file=out)
    for p in found:
        print("  " + p, file=out)
    return found


# ---------------------------------------------------------------- running


def nbconvert(entry: Entry, allow_production: bool) -> int:
    """Execute ``entry``'s notebook with ``jupyter nbconvert`` and save the executed copy. Returns its exit code."""
    nb = QWEN4 / entry.notebook
    env = {
        **os.environ,
        "BENCH_REP": str(entry.rep),
        "BENCH_CELLS": ",".join(entry.cells or ()),
        "BENCH_QUIET_PRODUCTION": "0" if allow_production else "1",
    }
    argv = [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(nb),
        "--output-dir", str(nb.parent / "out"), "--output", f"{entry.phase}-r{entry.rep}.ipynb",
        "--ExecutePreprocessor.timeout=-1",
    ]  # fmt: skip
    return subprocess.run(argv, env=env, cwd=nb.parent).returncode


def run(entries: list[Entry], runner=nbconvert, allow_production: bool = False) -> dict:
    """Run the entries in order, skipping finished ones. Returns ``{"ran", "skipped", "failed", "stopped"}``.

    Args:
        entries: The queue.
        runner: Executes one entry and returns its exit code. ``nbconvert`` by default; tests pass a fake.
        allow_production: Let servers start while production is up (the smoke run).
    """
    started = time.time()
    total_units = sum(len(e.units()) for e in entries)
    result = {"ran": [], "skipped": [], "failed": [], "stopped": False}
    in_a_row = 0

    def status(current, **extra):
        done = sum(u.done for e in entries for u in e.units())
        units.update_status(
            queue_started=started,
            elapsed_s=time.time() - started,
            current=current,
            lines_total=len(entries),
            lines_done=len(result["ran"]) + len(result["skipped"]),
            units_done=done,
            units_total=total_units,
            left_s=remaining_s(entries),
            failures=result["failed"],
            **extra,
        )

    for e in entries:
        if units.stop_file().exists():
            result["stopped"] = True
            break
        if all(u.done for u in e.units()):
            result["skipped"].append(e.name)
            continue
        status(e.name, state="running")
        code = runner(e, allow_production)
        if code == 0 and all(u.done for u in e.units()):
            result["ran"].append(e.name)
            in_a_row = 0
        elif units.stop_file().exists():
            result["stopped"] = True
            break
        else:
            result["failed"].append({"line": e.name, "exit_code": code, "at": time.time()})
            in_a_row += 1
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                break
    state = "stopped" if result["stopped"] else "failed" if in_a_row >= MAX_FAILURES_IN_A_ROW else "finished"
    status(None, state=state)
    return result


def main(argv: list[str] | None = None) -> int:
    """The command line. See the module docstring."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--queue", type=Path, default=QUEUE, help="the queue file (default: bench/queue.txt)")
    p.add_argument("--dry-run", action="store_true", help="list the units and check inputs; run nothing")
    p.add_argument("--write-queue", action="store_true", help="write the default full-run queue and exit")
    p.add_argument("--allow-production", action="store_true", help="start servers while production is up")
    a = p.parse_args(argv)
    if a.write_queue:
        write_queue(a.queue)
        print(f"wrote {a.queue}")
        return 0
    entries = parse(a.queue.read_text())
    if a.dry_run:
        return 1 if dry_run(entries) else 0
    found = problems(entries)
    if found:
        print("not starting:\n  " + "\n  ".join(found))
        return 1
    units.update_status(queue=str(a.queue.resolve()))  # so the dashboard shows this queue
    r = run(entries, allow_production=a.allow_production)
    print(f"ran {len(r['ran'])}, skipped {len(r['skipped'])}, failed {len(r['failed'])}, stopped {r['stopped']}")
    return 1 if r["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
