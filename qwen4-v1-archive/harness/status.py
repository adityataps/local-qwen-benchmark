"""Live status of the screening run.

  python3 -I harness/status.py [--run-id screen-20261204]           one snapshot
  while true; do clear; python3 -I harness/status.py; sleep 10; done   live view

Shows: service state (ops.sh), memory now, each runtime config's progress through its plan,
the cell in flight (requests done, elapsed), what the server is doing right now, and a table
of finished cells.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
RUNS = HERE / "runs"


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def mem():
    vm = sh("vm_stat")
    page = int(re.search(r"page size of (\d+)", vm).group(1))
    wired = int(re.search(r"Pages wired down:\s+(\d+)", vm).group(1)) * page / 2**30
    return f"wired {wired:.1f} GiB, free {sh('sysctl', '-n', 'kern.memorystatus_level').strip()}%"


def server_now():
    """Last meaningful line from whichever test server is running."""
    lines = []
    ol = HERE / "logs/ollama-screen.log"
    if ol.exists() and time.time() - ol.stat().st_mtime < 60:
        last = [
            l
            for l in ol.read_text(errors="replace").splitlines()[-30:]
            if "Prompt processing progress" in l or "completion" in l
        ]
        if last:
            m = re.search(r"processed=(\d+) total=(\d+)", last[-1])
            lines.append(f"ollama: prefill {m.group(1)}/{m.group(2)} tokens" if m else "ollama: " + last[-1][-120:])
        else:
            lines.append("ollama: decoding")
    for log in glob.glob(str(RUNS / "servers/*/server.log")):
        if time.time() - os.path.getmtime(log) < 60:
            tail = Path(log).read_text(errors="replace").splitlines()[-40:]
            mtp = [l for l in tail if "MTP[" in l and "accept=" in l]
            done = [l for l in tail if "Chat completion:" in l]
            lab = Path(log).parent.name
            if done:
                lines.append(f"{lab}: last completion: {re.sub(r'^.*Chat completion: ', '', done[-1])[:140]}")
            if mtp:
                m = re.search(r"accept=(\d+/\d+ \([\d.]+%\))", mtp[-1])
                lines.append(f"{lab}: last MTP segment accept {m.group(1) if m else '?'}")
    return lines or ["(no server activity in the last minute)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="screen-20261204")
    a = ap.parse_args()
    run = RUNS / a.run_id
    print(f"{datetime.now():%F %T}   run {a.run_id}   memory: {mem()}")
    print(sh(str(HERE / "ops/ops.sh"), "status").rstrip())
    print()
    for plan_f in sorted(run.glob("*.plan.json")):
        label = plan_f.name.removesuffix(".plan.json")
        plan = json.loads(plan_f.read_text())
        wlog = (run / f"{label}.window.log").read_text().splitlines()
        started = [l for l in wlog if re.search(r"\[\d+/\d+\]", l)]
        finished = [l for l in wlog if "done in" in l or "FAILED" in l]
        state = "finished" if any(l.endswith("finished") for l in wlog) else f"{len(finished)}/{len(plan)} done"
        t_first = datetime.strptime(wlog[0][:19], "%Y-%m-%d %H:%M:%S")
        elapsed = (datetime.now() - t_first).total_seconds() / 60
        eta = ""
        if finished and "done" in state:
            per = elapsed / len(finished)
            eta = f", ~{per * (len(plan) - len(finished)):.0f} min left (avg {per:.1f} min/run)"
        print(f"■ {label}: {state}, {elapsed:.0f} min elapsed{eta}")
        if "done" in state and len(started) > len(finished):
            cur = started[-1]
            kind_cell = re.search(r"\] (\S+) (\S+)", cur)
            t_cur = datetime.strptime(cur[:19], "%Y-%m-%d %H:%M:%S")
            cell_dir = (
                run if kind_cell.group(1) == "cell" else RUNS / "_anchors" / a.run_id / f"{label}-{kind_cell.group(1)}"
            ) / f"{label}__{kind_cell.group(2)}"
            prog = cell_dir / "progress.jsonl"
            n, last = 0, None
            if prog.exists() and prog.stat().st_mtime >= t_cur.timestamp():
                recs = [json.loads(l) for l in prog.read_text().splitlines()[1:]]
                n, last = len(recs), (recs[-1] if recs else None)
            phase = (
                f"{n}/12 requests"
                if prog.exists() and prog.stat().st_mtime >= t_cur.timestamp()
                else "priming / warm-up"
            )
            print(
                f"  ▶ now: {kind_cell.group(1)} {kind_cell.group(2)} — {phase}, {(datetime.now() - t_cur).total_seconds() / 60:.1f} min in"
            )
            if last:
                print(
                    f"    last request {last['job']}: ttft {last['ttft_s'] or 0:.2f}s, decode {last['decode_tps'] or 0:.1f} tok/s, "
                    f"out {last['completion_tokens']}, cached {last['cached_tokens']}/{last['prompt_tokens']}"
                    + (f"  ERROR {last['error']}" if last.get("error") else "")
                )
    print()
    for l in server_now():
        print("  " + l)
    rows = []
    for f in sorted(run.glob("*/summary.json")):
        s = json.loads(f.read_text())
        rows.append(
            (
                s["label"],
                f"c{s['concurrency']}-{s['cache']}-think{s['thinking']}",
                s["errors"],
                f"{s['hit_cap']}/{s['jobs']}",
                s["makespan_s"],
                s["aggregate_tps"],
                s["ttft_p50_s"] or 0,
                s["decode_tps_p50"] or 0,
                s["cached_fraction_mean"] or 0,
                s["peak_wired_gib"] or 0,
                (s.get("server") or {}).get("accept_rate"),
            )
        )
    if rows:
        print()
        print(
            f"{'config':<16} {'cell':<17} {'err':>3} {'cap':>5} {'makespan':>8} {'agg t/s':>7} {'ttft p50':>8} {'decode':>6} {'cached':>6} {'wired':>6} {'MTP acc':>7}"
        )
        for r in sorted(rows):
            acc = f"{r[10]:.2f}" if r[10] is not None else "-"
            print(
                f"{r[0]:<16} {r[1]:<17} {r[2]:>3} {r[3]:>5} {r[4]:>7.0f}s {r[5]:>7.1f} {r[6]:>7.2f}s {r[7]:>6.1f} {r[8]:>6.2f} {r[9]:>5.1f}G {acc:>7}"
            )


if __name__ == "__main__":
    main()
