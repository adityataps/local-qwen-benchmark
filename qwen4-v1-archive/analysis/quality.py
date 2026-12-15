"""Answer-quality gate for a run: per-reply sanity checks plus an MTP-on vs MTP-off text comparison.

  python3 -I analysis/quality.py runs/final-20261205

Per reply (every requests.jsonl under the run): error-free, no tool calls (the jobs forbid them),
a visible answer (unless thinking used the whole budget: reported as think-only), the share of the 512-token budget spent thinking, and a repetition score (the share
of 8-word windows that repeat an earlier window; looping output scores high).

MTP check: speculative decoding at temperature 0 should not change the text. Within one repetition
every runtime gets byte-identical prompts (bench.py --turn-salt), so for each job the MTP-on and
MTP-off replies at C1 (no batching) are compared: identical, or how far they agree before diverging.
Batched cells (C2, C4) are reported too, but batching itself can change low-order numerics.
Ollama loads different weights, so its replies are only checked per reply, never compared.
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def repetition(text, n=8):
    w = re.findall(r"\w+", text.lower())
    grams = [tuple(w[i : i + n]) for i in range(max(0, len(w) - n + 1))]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def agree_prefix(a, b):
    """Words two texts share before they first differ."""
    wa, wb = a.split(), b.split()
    k = 0
    while k < min(len(wa), len(wb)) and wa[k] == wb[k]:
        k += 1
    return k, min(len(wa), len(wb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--max-repetition", type=float, default=0.15)
    a = ap.parse_args()
    run = Path(a.run)
    recs = []
    for f in sorted(run.rglob("requests.jsonl")):
        if "_superseded" in f.parts:
            continue
        rep = next((p for p in f.parts if re.fullmatch(r"r\d+", p)), "-")
        label, cell = f.parent.name.split("__")
        for line in f.read_text().splitlines():
            r = json.loads(line)
            r.update(rep=rep, label=label, cellname=cell)
            recs.append(r)

    print(f"{len(recs)} replies from {run}\n")
    print(
        f"{'runtime':<16} {'cell':<17} {'n':>3} {'err':>3} {'tools':>5} {'empty':>5} {'th-only':>7} {'think%':>6} {'rep p50':>7} {'rep max':>7}  flagged"
    )
    groups = defaultdict(list)
    for r in recs:
        groups[(r["label"], r["cellname"])].append(r)
    failed = []
    for (label, cell), rs in sorted(groups.items()):
        # No visible answer because thinking used the whole 512-token budget is a cap artifact, counted
        # separately ("think-only"); an empty answer with budget left over is a failure ("empty").
        blank = [r for r in rs if not (r.get("content_text") or "").strip()]
        think_only = [
            r for r in blank if (r.get("reasoning_text") or "").strip() and r.get("finish_reason") == "length"
        ]
        empty = [r for r in blank if r not in think_only]
        reps = [repetition(r.get("content_text") or "") for r in rs]
        # Ollama reports no reasoning token count: estimate from text length (~4 characters per token)
        think = [
            min(
                1.0,
                (r.get("reasoning_tokens") or len(r.get("reasoning_text") or "") / 4)
                / max(1, r["completion_tokens"] or 1),
            )
            for r in rs
        ]
        flagged = [f"{r['rep']}/{r['job']}" for r, x in zip(rs, reps, strict=True) if x > a.max_repetition]
        errs = sum(1 for r in rs if r.get("error"))
        tools = sum(r.get("tool_calls") or 0 for r in rs)
        print(
            f"{label:<16} {cell:<17} {len(rs):>3} {errs:>3} {tools:>5} {len(empty):>5} {len(think_only):>7} {100 * statistics.median(think):>5.0f}% "
            f"{statistics.median(reps):>7.3f} {max(reps):>7.3f}  {' '.join(flagged) or '-'}"
        )
        if errs or tools or empty or flagged:
            failed.append((label, cell))

    print("\nMTP on vs off (same rep, same job, same cell):")
    by = {(r["rep"], r["cellname"], r["job"], r["label"]): r for r in recs}
    rows = defaultdict(lambda: [0, 0, []])  # cell -> identical, compared, agreement fractions
    for (rep, cell, job, label), on in by.items():
        if label != "omlx-mtp-on":
            continue
        off = by.get((rep, cell, job, "omlx-mtp-off"))
        if not off:
            continue
        for part in ("content_text", "reasoning_text"):
            ta, tb = on.get(part) or "", off.get(part) or ""
            if not ta.strip() and not tb.strip():
                continue  # nothing to compare (e.g. no reasoning with thinking off)
            row = rows[(cell, part)]
            row[1] += 1
            if ta == tb:
                row[0] += 1
                row[2].append(1.0)
            else:
                k, m = agree_prefix(ta, tb)
                row[2].append(k / m if m else 0.0)
    if not rows:
        print("  (no paired replies: needs omlx-mtp-on and omlx-mtp-off with the same --turn-salt)")
    for (cell, part), (same, n, fr) in sorted(rows.items()):
        print(
            f"  {cell:<17} {part:<15} identical {same}/{n}, words agreed before first difference: median {100 * statistics.median(fr):.0f}%"
        )

    print(
        "\nGATE:",
        "PASS (no errors, tool calls, empty answers or looping)"
        if not failed
        else "CHECK " + ", ".join(f"{l} {c}" for l, c in failed),
    )


if __name__ == "__main__":
    main()
