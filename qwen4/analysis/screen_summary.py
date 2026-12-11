"""Phase 3 screen table: total throughput, decode speed, TPOT (time per output token, ms), time to first token, cache share and MTP acceptance
per cell for the three runtimes.

  python3 -I analysis/screen_summary.py <run-dir>      e.g. runs/screen-20261204 or results/screen-20261204

Reads <run-dir>/*/summary.json (runs/ layout) or <run-dir>/*.summary.json (results/ layout); cells whose name starts with _ are skipped.
"""

import glob
import json
import os
import sys

os.chdir(sys.argv[1])
rows = {}
for f in glob.glob("*/summary.json") + glob.glob("*.summary.json"):
    if f.startswith("_"):
        continue
    s = json.load(open(f))
    cell = f"c{s['concurrency']}-{s['cache']}-{s['thinking']}"
    rows.setdefault(cell, {})[s["label"]] = s
ORDER = ["ollama-baseline", "omlx-mtp-off", "omlx-mtp-on", "mtplx-off", "mtplx-mtp", "mtplx-dflash"]
present = {l for r in rows.values() for l in r}  # runtimes in this run: known ones in a fixed order, then any others
labs = [l for l in ORDER if l in present] + sorted(present - set(ORDER))


def g(r, l, k):
    return (r.get(l) or {}).get(k) or 0


short = "/".join({"ollama-baseline": "oll", "omlx-mtp-off": "off", "omlx-mtp-on": "on"}.get(l, l) for l in labs)
print(
    f"cell             agg({short})        decode p50({short})   tpot p50 ms({short})  ttft p50({short})    cached({short})  acc"
)
for c in sorted(rows, key=lambda x: (x.split("-")[1], x.split("-")[2], x)):
    r = rows[c]
    acc = ((r.get("omlx-mtp-on") or {}).get("server") or {}).get("accept_rate") or 0
    print(
        f"{c:16} "
        + "/".join(f"{g(r, l, 'aggregate_tps'):6.1f}" for l in labs)
        + "   "
        + "/".join(f"{g(r, l, 'decode_tps_p50'):6.1f}" for l in labs)
        + "   "
        + "/".join(f"{g(r, l, 'tpot_p50_ms'):6.2f}" for l in labs)
        + "   "
        + "/".join(f"{g(r, l, 'ttft_p50_s'):5.2f}" for l in labs)
        + "   "
        + "/".join(f"{g(r, l, 'cached_fraction_mean'):.2f}" for l in labs)
        + f"   {acc:.2f}"
    )
print("peak wired:", {l: round(max(rows[c][l]["peak_wired_gib"] for c in rows if l in rows[c]), 1) for l in labs})
print("min free %:", {l: min((rows[c][l].get("min_free_pct") or 100) for c in rows if l in rows[c]) for l in labs})
print(
    "errors:",
    sum(rows[c][l]["errors"] for c in rows for l in rows[c]),
    "cells:",
    sum(len(rows[c]) for c in rows),
    "hit cap:",
    sum(rows[c][l]["hit_cap"] for c in rows for l in rows[c]),
    "tool calls:",
    sum(rows[c][l].get("with_tool_calls") or 0 for c in rows for l in rows[c]),
)
