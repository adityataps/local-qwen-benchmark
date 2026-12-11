"""Backfill TPOT (time per output token) into cells measured before bench.py recorded it (2026-12-10).

  python3 -I add_tpot.py [--dry-run]

TPOT is the mean gap between streamed tokens after the first: (t_last - t_first) / (completion_tokens - 1).
bench.py already stored its inverse as decode_tps, so tpot_ms = 1000 / decode_tps exactly; nothing is re-measured.
Adds `tpot_ms` to every request record and `tpot_p50_ms` (median over error-free requests, the same median
bench.py uses for the other p50s) to every cell summary, under runs/ and results/. Only adds fields; safe to rerun.
"""

import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None


def insert_after(d, after, key, value):
    """Copy of d with key placed right after `after` (or at the end), replacing any earlier value."""
    out = {}
    for k, v in d.items():
        if k == key:
            continue
        out[k] = v
        if k == after:
            out[key] = value
    out.setdefault(key, value)
    return out


def write(path, text, dry):
    if not dry:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)


def cells():
    """(requests.jsonl, summary.json) pairs: runs/ keeps <cell>/{requests.jsonl,summary.json}, results/ <cell>.{requests.jsonl,summary.json}."""
    for f in sorted((HERE / "runs").glob("**/requests.jsonl")):
        yield f, f.with_name("summary.json")
    for f in sorted((HERE / "results").glob("**/*.requests.jsonl")):
        yield f, f.with_name(f.name.removesuffix(".requests.jsonl") + ".summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    n_cells = n_req = 0
    for reqf, sumf in cells():
        if not sumf.exists():
            continue
        summary = json.loads(sumf.read_text())
        if "decode_tps_p50" not in summary:  # not a bench.py cell
            continue
        recs = [json.loads(l) for l in reqf.open() if l.strip()]
        recs = [
            insert_after(r, "decode_tps", "tpot_ms", 1000 / r["decode_tps"] if r.get("decode_tps") else None)
            for r in recs
        ]
        write(reqf, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), a.dry_run)
        tpot = med([r["tpot_ms"] for r in recs if not r.get("error") and r["tpot_ms"]])
        write(sumf, json.dumps(insert_after(summary, "decode_tps_p50", "tpot_p50_ms", tpot), indent=2), a.dry_run)
        n_cells += 1
        n_req += len(recs)
    print(f"{'would update' if a.dry_run else 'updated'} {n_cells} cells, {n_req} requests")


if __name__ == "__main__":
    main()
