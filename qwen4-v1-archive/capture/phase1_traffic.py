"""Phase 1: characterize OpenClaw's real model traffic.

Reads assistant messages from every OpenClaw agent database (read-only) and
summarizes the requests served by the local oMLX provider: prompt sizes,
cache reuse, output and reasoning lengths, tool-call share, latency, and how
often requests overlap in time (true concurrency).

Usage: python3 -I capture/phase1_traffic.py [--since YYYY-MM-DD] [--provider omlx-macstudio] [--csv out.csv]
Message content is never read or printed: only usage metadata.
"""

import argparse
import csv
import glob
import json
import os
import sqlite3
import statistics as st
from datetime import UTC, datetime

try:
    import zstandard

    _dctx = zstandard.ZstdDecompressor()
except ImportError:
    _dctx = None


def load(j, z):
    if j:
        return json.loads(j)
    if z is not None and _dctx:
        return json.loads(_dctx.decompress(z))
    return None


def iso_ms(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def rows(provider, since_ms):
    for f in sorted(glob.glob(os.path.expanduser("~/.openclaw/agents/*/agent/openclaw-agent.sqlite"))):
        agent = f.split("/agents/")[1].split("/")[0]
        agent = "MozzyBot" if agent.startswith("bot-") else agent
        db = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        keys = dict(db.execute("select session_id, session_key from session_windows"))
        q = (
            "select session_id, event_json, event_zstd from transcript_events "
            "where message_role='assistant' and created_at >= ?"
        )
        for sid, j, z in db.execute(q, (since_ms,)):
            e = load(j, z)
            if not e:
                continue
            m = e.get("message", {})
            if provider and m.get("provider") != provider:
                continue
            u = m.get("usage") or {}
            cu = u.get("contextUsage") or {}
            try:
                start, end = int(m["timestamp"]), iso_ms(e["timestamp"])
            except (KeyError, ValueError, TypeError):
                continue
            key = keys.get(sid) or ""
            yield {
                "class": "cron" if ":cron:" in f":{key}" else "interactive",
                "agent": agent,
                "session": sid,
                "provider": m.get("provider"),
                "model": m.get("model"),
                "start_ms": start,
                "end_ms": end,
                "latency_s": (end - start) / 1000,
                "prompt": cu.get("promptTokens") or u.get("input"),
                "cached": u.get("cacheRead") or 0,
                "output": u.get("output") or 0,
                "reasoning": u.get("reasoningTokens") or 0,
                "stop": m.get("stopReason"),
            }


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None


def dist(name, xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return f"{name:<22} n=0"
    return (
        f"{name:<22} n={len(xs):<5} p10={pct(xs, 10):>8.1f} p50={pct(xs, 50):>8.1f} "
        f"p90={pct(xs, 90):>8.1f} max={max(xs):>8.1f} mean={st.mean(xs):>8.1f}"
    )


def overlap(reqs):
    """Share of busy time spent at each concurrency level (sweep over start/end events)."""
    ev = sorted([(r["start_ms"], 1) for r in reqs] + [(r["end_ms"], -1) for r in reqs])
    level, last, busy = 0, None, {}
    for t, d in ev:
        if last is not None and level > 0:
            busy[level] = busy.get(level, 0) + (t - last)
        level += d
        last = t
    total = sum(busy.values()) or 1
    return {k: v / total for k, v in sorted(busy.items())}, max(busy) if busy else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-27")
    ap.add_argument("--provider", default="omlx-macstudio")
    ap.add_argument("--csv")
    ap.add_argument("--class", dest="cls", choices=["cron", "interactive"], help="only this traffic class")
    a = ap.parse_args()
    since = int(datetime.fromisoformat(a.since).replace(tzinfo=UTC).timestamp() * 1000)
    reqs = list(rows(a.provider, since))
    if a.cls:
        reqs = [r for r in reqs if r["class"] == a.cls]
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(reqs[0]))
            w.writeheader()
            w.writerows(reqs)

    print(f"OpenClaw {a.cls or 'all'} requests to {a.provider} since {a.since}: {len(reqs)}")
    agents = {}
    for r in reqs:
        agents[r["agent"]] = agents.get(r["agent"], 0) + 1
    print("by agent:", agents)
    print()
    print(dist("prompt tokens", [r["prompt"] for r in reqs]))
    print(dist("cached tokens", [r["cached"] for r in reqs]))
    hit = [r["cached"] / r["prompt"] for r in reqs if r["prompt"]]
    print(dist("cache hit fraction", hit))
    print(f"{'':<22} cold (<10% cached): {sum(h < 0.1 for h in hit) / len(hit):.0%} of requests")
    print(dist("output tokens", [r["output"] for r in reqs]))
    print(dist("reasoning tokens", [r["reasoning"] for r in reqs]))
    print(f"{'':<22} requests with any reasoning: {sum(r['reasoning'] > 0 for r in reqs) / len(reqs):.0%}")
    print(dist("latency s", [r["latency_s"] for r in reqs]))
    stops = {}
    for r in reqs:
        stops[r["stop"]] = stops.get(r["stop"], 0) + 1
    print("stop reasons:", stops)
    shares, peak = overlap(reqs)
    print()
    print("concurrency, share of busy time:", {k: f"{v:.1%}" for k, v in shares.items()}, "peak:", peak)


if __name__ == "__main__":
    main()
