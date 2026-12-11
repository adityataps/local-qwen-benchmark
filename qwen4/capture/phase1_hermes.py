"""Phase 1 for Hermes: what Hermes actually sends to the prod oMLX server. Read-only, metadata only.

  python3 -I capture/phase1_hermes.py [--since 2026-11-25] [--base-url http://127.0.0.1:8002/v1]

Hermes stores token usage per session, not per request (~/.hermes/state.db `sessions`), so prompt
size is a per-session mean: (input + cache_read) / api_calls. Request timing comes from the
`messages` table: each assistant message ends a model call that started at the previous message
in that session (a user message or a tool result). Calls longer than 10 min are dropped as idle gaps.
Concurrency is reported for Hermes alone and combined with OpenClaw's Phase 1 requests
(private/phase1_requests.csv), since both share the same prod server.
"""

import argparse
import csv
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
DB = Path.home() / ".hermes/state.db"


def overlap(iv):
    ev = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv])
    level, last, busy = 0, None, {}
    for t, d in ev:
        if last is not None and level > 0:
            busy[level] = busy.get(level, 0) + (t - last)
        level += d
        last = t
    total = sum(busy.values()) or 1
    return {k: f"{v / total:.1%}" for k, v in sorted(busy.items())}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-25")
    ap.add_argument("--base-url", default="http://127.0.0.1:8002/v1")
    a = ap.parse_args()
    since = datetime.fromisoformat(a.since).replace(tzinfo=UTC).timestamp()
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

    sess = db.execute(
        """SELECT id, source, model, api_call_count, input_tokens, cache_read_tokens, output_tokens,
                         reasoning_tokens FROM sessions
                         WHERE billing_base_url = ? AND api_call_count > 0 AND started_at >= ?""",
        (a.base_url, since),
    ).fetchall()
    print(f"Hermes sessions on {a.base_url} since {a.since}: {len(sess)}, model calls: {sum(s[3] for s in sess)}\n")
    print(
        f"{'source':<9} {'sessions':>8} {'calls':>6} {'mean prompt':>11} {'cached':>6} {'mean out':>8} {'mean think':>10}"
    )
    by = {}
    for s in sess:
        by.setdefault(s[1], []).append(s)
    for src, ss in sorted(by.items(), key=lambda x: -sum(s[3] for s in x[1])):
        calls = sum(s[3] for s in ss)
        prompt = sum(s[4] + s[5] for s in ss)
        print(
            f"{src:<9} {len(ss):>8} {calls:>6} {prompt / calls:>11.0f} {sum(s[5] for s in ss) / prompt:>6.0%} "
            f"{sum(s[6] for s in ss) / calls:>8.0f} {sum(s[7] for s in ss) / calls:>10.0f}"
        )
    weighted = [((s[4] + s[5]) / s[3], s[3]) for s in sess]
    flat = sorted(x for x, w in weighted for _ in range(w))
    print(
        f"\nper-call prompt (session means, weighted by calls): p10 {pct(flat, 10):.0f}  p50 {pct(flat, 50):.0f}  "
        f"p90 {pct(flat, 90):.0f}  max {max(flat):.0f}"
    )

    ids = [s[0] for s in sess]
    iv, lat, tool_turns = [], [], 0
    for sid in ids:
        rows = db.execute(
            "SELECT role, timestamp, finish_reason FROM messages WHERE session_id = ? AND typeof(timestamp) = 'real' "
            "ORDER BY timestamp",
            (sid,),
        ).fetchall()
        for prev, cur in zip(rows, rows[1:], strict=False):
            if cur[0] == "assistant" and 0 < cur[1] - prev[1] < 600:
                iv.append((prev[1], cur[1]))
                lat.append(cur[1] - prev[1])
                tool_turns += cur[2] == "tool_calls"
    print(f"\nmodel calls with timing: {len(iv)} (tool-call turns {tool_turns / max(1, len(iv)):.0%})")
    print(
        f"call duration s: p10 {pct(lat, 10):.1f}  p50 {pct(lat, 50):.1f}  p90 {pct(lat, 90):.1f}  max {max(lat):.1f}"
    )
    print("Hermes alone, share of busy time at each concurrency:", overlap(iv))

    oc = HERE / "private/phase1_requests.csv"
    if oc.exists():
        with open(oc) as fh:
            ociv = [
                (int(r["start_ms"]) / 1000, int(r["end_ms"]) / 1000)
                for r in csv.DictReader(fh)
                if int(r["start_ms"]) / 1000 >= since
            ]
        lo = max(min(s for s, _ in iv), min(s for s, _ in ociv))
        hi = min(max(e for _, e in iv), max(e for _, e in ociv))
        both = [x for x in iv + ociv if lo <= x[0] <= hi]
        print(
            f"Hermes + OpenClaw on the shared server ({datetime.fromtimestamp(lo):%m-%d} to {datetime.fromtimestamp(hi):%m-%d}, "
            f"{len(both)} calls):",
            overlap(both),
        )


if __name__ == "__main__":
    main()
