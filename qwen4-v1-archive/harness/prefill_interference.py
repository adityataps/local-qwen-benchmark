"""Chunked-prefill check: does a cold prompt arriving mid-reply stall a reply that's already streaming?

One run:
  1. prime session s1's prefix (warm cache), then start a long streamed reply on it (the "warm" stream);
  2. once the warm stream has produced tokens for --inject-after seconds, send a cold ~40K-token prompt
     (job s3q1 with a unique nonce in the tools and system prompt, so nothing is cached);
  3. record the arrival time of every warm chunk, and the cold request's time to first token.

Reported per run: the warm stream's median chunk gap before the cold prompt arrived, its longest gap
while the cold prompt was being read, total stall (sum of gaps > 0.5 s) in that window, and the warm
stream's tokens/s in that window vs before it. With chunked prefill off, expect one long stall about
as long as the cold prompt's read time; with it on, expect a slower but continuous warm stream.

  python3 -I harness/prefill_interference.py --base-url http://127.0.0.1:8002/v1 --model Qwen4-35B-A3B-oQ4e-mtp \
      --label chunked-on --reps 3 --out runs/<run-id>
Stdlib only.
"""

import argparse
import json
import statistics
import threading
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
LONG_ASK = (
    "Without calling any tools, write a numbered list of 300 distinct, practical Linux and homelab "
    "troubleshooting tips, one short line each. Do not stop early."
)


def stream(base_url, body, headers, log):
    """Streams one request; appends (time, n_chars) for every chunk with text to `log`. Returns a dict."""
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer bench", **headers},
    )
    r = {"t_send": time.time(), "t_first": None, "usage": None, "error": None, "finish_reason": None}
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("usage"):
                    r["usage"] = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    txt = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                    if txt or d.get("tool_calls"):
                        now = time.time()
                        r["t_first"] = r["t_first"] or now
                        log.append((now, len(txt)))
                    if ch.get("finish_reason"):
                        r["finish_reason"] = ch["finish_reason"]
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"
    r["t_done"] = time.time()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--inject-after", type=float, default=3.0)
    ap.add_argument("--warm-max-tokens", type=int, default=6000)
    ap.add_argument("--jobs", default=str(HERE / "private/jobs.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    spec = json.loads(Path(a.jobs).read_text())
    jobs = {j["id"]: j for j in spec["jobs"]}
    warm_job, cold_job = jobs["s1q1"], jobs["s3q1"]
    out = Path(a.out) / f"interference__{a.label}"
    out.mkdir(parents=True, exist_ok=True)

    def body(messages, max_tokens, tools, effort):
        return {
            "model": a.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "max_tokens": max_tokens,
            "max_completion_tokens": max_tokens,
            "reasoning_effort": effort,
        }

    sid = f"bench-interf-{uuid.uuid4().hex[:8]}"
    hdr = {"x-session-affinity": sid, "session_id": sid}
    prefix = json.loads(json.dumps(warm_job["messages"][: warm_job["prefix_messages"]]))
    p = stream(
        a.base_url, body(prefix + [{"role": "user", "content": "Reply with OK."}], 1, spec["tools"], "off"), hdr, []
    )
    print(
        f"primed warm session: {p['t_done'] - p['t_send']:.1f}s" + (f" ERROR {p['error']}" if p["error"] else ""),
        flush=True,
    )

    runs = []
    for rep in range(1, a.reps + 1):
        warm_log, cold_log, res = [], [], {}
        warm_msgs = prefix + [{"role": "user", "content": f"[turn {uuid.uuid4().hex[:8]}] {LONG_ASK}"}]
        tw = threading.Thread(
            target=lambda res=res, warm_msgs=warm_msgs, warm_log=warm_log: res.__setitem__(
                "warm", stream(a.base_url, body(warm_msgs, a.warm_max_tokens, spec["tools"], "off"), hdr, warm_log)
            )
        )
        tw.start()
        while not warm_log and tw.is_alive():
            time.sleep(0.05)
        time.sleep(a.inject_after)

        nonce = uuid.uuid4().hex
        cmsgs = json.loads(json.dumps(cold_job["messages"]))
        cmsgs[0]["content"] = f"[bench-nonce {nonce}]\n" + cmsgs[0]["content"]
        ctools = json.loads(json.dumps(spec["tools"]))
        ctools[0]["function"]["description"] = f"[bench-nonce {nonce}] " + (
            ctools[0]["function"].get("description") or ""
        )
        csid = f"bench-cold-{uuid.uuid4().hex[:12]}"
        cold = stream(
            a.base_url, body(cmsgs, 32, ctools, "off"), {"x-session-affinity": csid, "session_id": csid}, cold_log
        )
        tw.join()
        warm = res["warm"]

        c0, c1 = cold["t_send"], cold["t_first"] or cold["t_done"]
        times = [t for t, _ in warm_log]
        gaps = [(times[i - 1], times[i] - times[i - 1]) for i in range(1, len(times))]
        before = [g for t, g in gaps if t < c0]
        during = [g for t, g in gaps if c0 <= t < c1]
        n_before = sum(1 for t in times if t < c0)
        n_during = sum(1 for t in times if c0 <= t < c1)
        before_span = (c0 - times[0]) if times else 0
        rec = {
            "rep": rep,
            "label": a.label,
            "warm_error": warm["error"],
            "cold_error": cold["error"],
            "warm_completion_tokens": (warm["usage"] or {}).get("completion_tokens"),
            "warm_outlasted_cold_prefill": bool(times) and times[-1] >= c1,
            "cold_prompt_tokens": (cold["usage"] or {}).get("prompt_tokens"),
            "cold_cached_tokens": ((cold["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
            "cold_ttft_s": c1 - c0,
            "warm_gap_median_before_s": statistics.median(before) if before else None,
            "warm_gap_median_during_s": statistics.median(during) if during else None,
            "warm_gap_max_during_s": max(during) if during else (c1 - c0),
            "warm_stall_total_during_s": sum(g for g in during if g > 0.5),
            "warm_chunks_per_s_before": n_before / before_span if before_span > 0 else None,
            "warm_chunks_per_s_during": n_during / (c1 - c0) if c1 > c0 else None,
        }
        runs.append(rec)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        (out / f"rep{rep}.chunks.json").write_text(json.dumps({"warm": warm_log, "cold_send": c0, "cold_first": c1}))
        time.sleep(5)

    ok = [r for r in runs if not r["warm_error"] and not r["cold_error"]]
    med = lambda k: statistics.median([r[k] for r in ok if r[k] is not None]) if ok else None
    summary = {
        "label": a.label,
        "reps": len(runs),
        "ok": len(ok),
        "all_warm_outlasted": all(r["warm_outlasted_cold_prefill"] for r in ok),
        **{
            f"median_{k}": med(k)
            for k in [
                "cold_ttft_s",
                "warm_gap_median_before_s",
                "warm_gap_median_during_s",
                "warm_gap_max_during_s",
                "warm_stall_total_during_s",
                "warm_chunks_per_s_before",
                "warm_chunks_per_s_during",
            ]
        },
        "runs": runs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1, default=str))


if __name__ == "__main__":
    main()
