"""Export the Qwen4 experiment's results into qwen4/results/ for Git: metrics only, no prompt or reply text.

  python3 -I analysis/export_results.py

runs/ (≈370 GB, mostly server caches) and private/ hold real agent prompts and replies and stay out of
Git. This copies what the analysis needs and nothing else:
  results/<run>/[rN/]<cell>.summary.json    per-cell summary (speeds, cache, memory, MTP counters)
  results/<run>/[rN/]<cell>.requests.jsonl  per-request metrics, with content_text and reasoning_text removed
  results/<run>/*.txt                        the summary tables (screen_summary / final_summary / quality)
  results/phase1/*.txt                       Phase 1 traffic aggregates (counts and percentiles only)
  results/phase5/<run>/results.jsonl         per-run scores, timings, token and tool counts (no transcripts)
  results/phase5/<run>/summary.txt           phase5/summarize.py output
Superseded cells (runs/*/_superseded) are left out. Re-running overwrites results/.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
RUNS, OUT = HERE / "runs", HERE / "results"
SCREENS = ["screen-20261204", "hermes-screen-20261205"]
FINALS = ["final-20261205", "hermes-final-20261205"]
PHASE5 = ["p5-20261205", "p5b-gw-20261205"]
TEXT_FIELDS = {"content_text", "reasoning_text"}


def run(cmd):
    p = subprocess.run([sys.executable, "-I", *cmd], cwd=HERE, capture_output=True, text=True)
    return p.stdout + (f"\n[stderr]\n{p.stderr}" if p.returncode else "")


def export_cells(src, dst):
    n = 0
    for cell in sorted(src.iterdir()):
        if not cell.is_dir() or cell.name.startswith("_") or not (cell / "summary.json").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cell / "summary.json", dst / f"{cell.name}.summary.json")
        if (cell / "requests.jsonl").exists():
            with open(cell / "requests.jsonl") as fi, open(dst / f"{cell.name}.requests.jsonl", "w") as fo:
                for line in fi:
                    r = json.loads(line)
                    fo.write(json.dumps({k: v for k, v in r.items() if k not in TEXT_FIELDS}) + "\n")
        n += 1
    return n


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for r in SCREENS:
        n = export_cells(RUNS / r, OUT / r)
        (OUT / r / "screen_summary.txt").write_text(run(["analysis/screen_summary.py", str(RUNS / r)]))
        print(f"{r}: {n} cells")
    for r in FINALS:
        n = sum(export_cells(RUNS / r / f"r{i}", OUT / r / f"r{i}") for i in (1, 2, 3))
        (OUT / r / "final_summary.txt").write_text(run(["analysis/final_summary.py", f"runs/{r}"]))
        (OUT / r / "quality.txt").write_text(run(["analysis/quality.py", f"runs/{r}"]))
        print(f"{r}: {n} cells")
    p1 = OUT / "phase1"
    p1.mkdir()
    (p1 / "openclaw_traffic.txt").write_text(run(["capture/phase1_traffic.py"]))
    (p1 / "hermes_traffic.txt").write_text(run(["capture/phase1_hermes.py"]))
    for r in PHASE5:
        src = RUNS / "phase5" / r
        if not (src / "results.jsonl").exists():
            continue
        d = OUT / "phase5" / r
        d.mkdir(parents=True)
        shutil.copy2(src / "results.jsonl", d / "results.jsonl")
        log = HERE / "runs/servers" / f"phase5-{r}-omlx-mtp-on/server.log"
        args = ["phase5/summarize.py", r] + (
            []
            if log.exists()
            else ["--server-log", str(Path.home() / ".local/share/llm-serving-trial/omlx-085/prod/logs/server.err.log")]
        )
        (d / "summary.txt").write_text(run(args))
        print(f"phase5/{r}: {sum(1 for _ in open(d / 'results.jsonl'))} runs")
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"results/: {sum(1 for f in OUT.rglob('*') if f.is_file())} files, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
