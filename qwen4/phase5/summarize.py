"""Phase 5: summarize a run: pass rates, time split into model time and agent overhead, tokens.

  python3 -I phase5/summarize.py <run-id> [--server-log PATH]

Model time is the sum of the oMLX request durations ("Chat completion: ... in X s") whose request
finished inside the run's time window; agent overhead = wall time - model time (requests are sequential
within a run). Helper requests are the small side calls an agent makes besides its main turns (OpenClaw's
per-step helper with max_tokens=9216, Hermes's title or compression calls): requests whose max_tokens is
not the main 16384.
"""

import argparse
import json
import re
import statistics as st
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINE = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) - omlx\.server - INFO - Chat completion: .*? (\d+) tokens in ([\d.]+)s.*?"
    r"prompt: (\d+), finish_reason=(\w+), max_tokens=(\d+)"
)


def load_log(path):
    out = []
    for line in open(path, errors="replace"):
        m = LINE.match(line)
        if m:
            t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S,%f").timestamp()
            out.append(
                {
                    "t": t,
                    "gen": int(m[2]),
                    "dur": float(m[3]),
                    "prompt": int(m[4]),
                    "finish": m[5],
                    "max_tokens": int(m[6]),
                }
            )
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--server-log", default="")
    a = ap.parse_args()
    root = HERE.parent / "runs/phase5" / a.run_id
    log = a.server_log or str(HERE.parent / f"runs/servers/phase5-{a.run_id}-omlx-mtp-on/server.log")
    reqs = load_log(log) if Path(log).exists() else []
    recs = [json.loads(l) for l in open(root / "results.jsonl")]
    for r in recs:
        mine = [
            q for q in reqs if r["start"] < q["t"] - q["dur"] and q["t"] <= r["end"] + 0.5
        ]  # request started inside the run
        main_ = [q for q in mine if q["max_tokens"] == 16384]
        r["model_s"] = round(sum(q["dur"] for q in mine), 1)
        r["helper_n"] = len(mine) - len(main_)
        r["helper_s"] = round(sum(q["dur"] for q in mine if q["max_tokens"] != 16384), 1)
        r["overhead_s"] = round(r["wall_s"] - r["model_s"], 1)
        r["peak_prompt"] = max((q["prompt"] for q in mine), default=None)
        r["gen_tokens"] = sum(q["gen"] for q in mine)
    scored = [r for r in recs if r["task"] != "warmup"]
    agents = sorted({r["agent"] for r in scored})
    tasks = sorted({r["task"] for r in scored})

    print(f"Phase 5 {a.run_id}: {len(scored)} scored runs\n")
    print("pass count per task (out of reps):")
    print(f"{'task':<6}" + "".join(f"{ag:>12}" for ag in agents))
    for t in tasks:
        print(
            f"{t:<6}"
            + "".join(
                f"{sum(1 for r in scored if r['agent'] == ag and r['task'] == t and r['pass'])}/"
                f"{sum(1 for r in scored if r['agent'] == ag and r['task'] == t)}".rjust(12)
                for ag in agents
            )
        )
    print()
    cols = [
        ("wall_s", "wall s"),
        ("model_s", "model s"),
        ("overhead_s", "overhead s"),
        ("model_calls", "model calls"),
        ("helper_n", "helper reqs"),
        ("helper_s", "helper s"),
        ("reasoning", "think tok"),
        ("gen_tokens", "gen tok"),
        ("tool_calls", "tool calls"),
        ("peak_prompt", "peak prompt"),
    ]
    print("medians per task:")
    print(f"{'task':<6}{'agent':<10}" + "".join(f"{c[1]:>12}" for c in cols))
    for t in tasks:
        for ag in agents:
            rs = [r for r in scored if r["agent"] == ag and r["task"] == t]
            print(f"{t:<6}{ag:<10}" + "".join(f"{med([r.get(c[0]) for r in rs]) or 0:>12.1f}" for c in cols))
    print("\nper agent, all tasks:")
    print(f"{'agent':<10}{'pass':>8}" + "".join(f"{c[1]:>12}" for c in cols) + f"{'sum wall s':>12}")
    for ag in agents:
        rs = [r for r in scored if r["agent"] == ag]
        print(
            f"{ag:<10}{sum(1 for r in rs if r['pass']):>4}/{len(rs):<3}"
            + "".join(f"{med([r.get(c[0]) for r in rs]) or 0:>12.1f}" for c in cols)
            + f"{sum(r['wall_s'] for r in rs):>12.0f}"
        )
    print("\nfailures:")
    for r in scored:
        if not r["pass"]:
            print(f"  r{r['rep']} {r['agent']} {r['task']}: {r['why']}")
    off = [r for r in recs if r.get("provider") not in ("omlx-bench", "custom") or r.get("rc") not in (0, None)]
    print(
        "\nruns off the bench provider or with a non-zero exit:",
        [(r["rep"], r["agent"], r["task"], r.get("provider"), r.get("rc")) for r in off] or "none",
    )
    (root / "summary.json").write_text(json.dumps(recs, indent=0))


if __name__ == "__main__":
    main()
