"""Phase 4 summary: each runtime x cell across repetitions, with the cell's position after the server start.

  python3 -I analysis/final_summary.py [runs/final-20261205]

The first cell after a server (re)start ran ~13% slow in Phase 4, for every runtime. Each value is
marked * when its cell ran first, and the 'excl. first' column averages only the other runs.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
run = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs/final-20261205"
ORDER = ["ollama-baseline", "omlx-mtp-off", "omlx-mtp-on", "mtplx-off", "mtplx-mtp", "mtplx-dflash"]
METRICS = [
    ("aggregate_tps", "total tok/s", "{:.0f}"),
    ("decode_tps_p50", "per-request decode tok/s", "{:.0f}"),
    ("tpot_p50_ms", "per-request TPOT p50 ms (time per output token = 1000 / decode tok/s)", "{:.2f}"),
    ("ttft_p50_s", "TTFT p50 s", "{:.2f}"),
    ("cached_fraction_mean", "cached", "{:.2f}"),
]

data = defaultdict(list)  # (label, cell) -> [(rep, first, summary)]
for plan in sorted(run.glob("r*/*.plan.json")):
    rep, label = plan.parent.name, plan.name.removesuffix(".plan.json")
    order = [c for _, c in json.loads(plan.read_text())]
    for pos, cell in enumerate(order):
        f = plan.parent / f"{label}__{cell}" / "summary.json"
        if f.exists():
            data[(label, cell)].append((rep, pos == 0, json.loads(f.read_text())))

cells = sorted({c for _, c in data})
present = {l for l, _ in data}  # runtimes in this run, known ones in a fixed order, then any others
LABELS = [l for l in ORDER if l in present] + sorted(present - set(ORDER))
for key, title, fmt in METRICS:
    print(f"\n{title}   (r1 / r2 / r3; * = first cell after server start)")
    print(f"{'cell':<17}" + "".join(f"{l:>34}" for l in LABELS))
    for cell in cells:
        line = f"{cell:<17}"
        for label in LABELS:
            runs = sorted(data.get((label, cell), []), key=lambda x: x[0])
            vals = " / ".join(fmt.format(s.get(key) or 0) + ("*" if first else "") for _, first, s in runs)
            rest = [s.get(key) or 0 for _, first, s in runs if not first]
            excl = f"  [{fmt.format(statistics.mean(rest))}]" if rest else "  [-]"
            line += f"{vals + excl:>34}"
        print(line)
print("\n[ ] = mean excluding first-cell runs")
acc = defaultdict(list)
for (label, cell), runs in data.items():
    for _, _, s in runs:
        if (s.get("server") or {}).get("accept_rate") is not None and label != "omlx-mtp-off":
            acc[cell].append(s["server"]["accept_rate"])
print("MTP acceptance (MTP on):", {c: " / ".join(f"{x:.2f}" for x in v) for c, v in sorted(acc.items())})
peak = {
    l: max((s.get("peak_wired_gib") or 0) for (lab, _), runs in data.items() if lab == l for _, _, s in runs)
    for l in LABELS
    if any(k[0] == l for k in data)
}
print("peak wired GiB:", {l: round(v, 1) for l, v in peak.items()})
print(
    "errors:",
    sum(s["errors"] for runs in data.values() for _, _, s in runs),
    " cells:",
    sum(len(r) for r in data.values()),
)
