"""Run all 12 screening cells for ONE runtime config (one server that's already up).

  python3 -I harness/run_cells.py --label omlx-mtp-on --base-url http://127.0.0.1:8003/v1 \
      --model Qwen4-35B-A3B-oQ4e-mtp --run-id screen-20261204 [--server-log <path>]

Order: start anchor -> 12 cells in a seeded random order -> end anchor.
The anchor is the c1-warm-thinkon cell. Comparing its start and end results gives the
noise and drift level for this window. The start anchor also carries the server warm-up.
Anchors go in runs/_anchors/ so the notebook's screening tables don't double-count them.
Each cell is a separate bench.py process, logged to runs/<run-id>/<label>.window.log.
"""

import argparse
import itertools
import json
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--server-log")
    ap.add_argument("--effort-off", default="off", help="reasoning_effort for thinking off (Ollama: none)")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--only", help="comma list of cells to run, e.g. c1-warm-thinkon (reruns)")
    ap.add_argument(
        "--jobs", help="job file for bench.py (default private/jobs.json = OpenClaw; private/jobs-hermes.json = Hermes)"
    )
    ap.add_argument("--turn-salt", help="passed to bench.py as <salt>-<cell>: identical warm prompts across runtimes")
    a = ap.parse_args()

    run = HERE / "runs" / a.run_id
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / f"{a.label}.window.log", "a")

    def say(msg):
        line = f"{datetime.now():%F %T} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    cells = [(c, cache, th) for c, cache, th in itertools.product([1, 2, 4], ["warm", "cold"], ["on", "off"])]
    random.Random(f"{a.seed}-{a.label}").shuffle(cells)
    name = lambda c: f"c{c[0]}-{c[1]}-think{c[2]}"
    if a.only:
        cells = [c for c in cells if name(c) in a.only.split(",")]
    anchor = (1, "warm", "on")
    plan = [("anchor-start", anchor)] + [("cell", c) for c in cells] + [("anchor-end", anchor)]
    if a.only:
        plan = [("cell", c) for c in cells]
    (run / f"{a.label}.plan.json").write_text(json.dumps([[k, name(c)] for k, c in plan]))
    say(f"== {a.label}: {len(plan)} runs, order: {' '.join(name(c) for _, c in plan)}")

    for i, (kind, (c, cache, th)) in enumerate(plan, 1):
        out = run if kind == "cell" else HERE / "runs" / "_anchors" / a.run_id / f"{a.label}-{kind}"
        cmd = [
            sys.executable,
            "-I",
            str(HERE / "harness/bench.py"),
            "--base-url",
            a.base_url,
            "--model",
            a.model,
            "--label",
            a.label,
            "--concurrency",
            str(c),
            "--cache",
            cache,
            "--thinking",
            th,
            "--out",
            str(out),
            "--effort-off",
            a.effort_off,
        ]
        if a.server_log:
            cmd += ["--server-log", a.server_log]
        if a.jobs:
            cmd += ["--jobs", a.jobs]
        if a.turn_salt:
            cmd += ["--turn-salt", f"{a.turn_salt}-{name((c, cache, th))}"]
        if i == 1:
            cmd.append("--warmup")
        say(f"[{i}/{len(plan)}] {kind} {name((c, cache, th))} ...")
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"{a.label}__{name((c, cache, th))}").mkdir(parents=True, exist_ok=True)
        (out / f"{a.label}__{name((c, cache, th))}" / "bench.stdout").write_text(p.stdout + p.stderr)
        try:
            s = json.loads((out / f"{a.label}__{name((c, cache, th))}" / "summary.json").read_text())
            say(
                f"    done in {time.time() - t:.0f}s: errors {s['errors']}, hit_cap {s['hit_cap']}/{s['jobs']}, "
                f"makespan {s['makespan_s']:.0f}s, agg {s['aggregate_tps']:.1f} tok/s, ttft p50 {s['ttft_p50_s'] or 0:.2f}s, "
                f"decode p50 {s['decode_tps_p50'] or 0:.1f} tok/s, cached {s['cached_fraction_mean'] or 0:.2f}, "
                f"peak wired {s['peak_wired_gib']:.1f} GiB"
                + (f", MTP accept {s['server']['accept_rate'] or 0:.2f}" if s.get("server") else "")
            )
        except Exception as e:
            say(f"    FAILED (rc {p.returncode}): {e}; tail: {(p.stdout + p.stderr)[-400:]}")
    say(f"== {a.label}: finished")


if __name__ == "__main__":
    main()
