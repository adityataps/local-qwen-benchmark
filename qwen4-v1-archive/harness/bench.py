"""Phase 2, step 3: run ONE cell of the experiment and record everything.

A cell = the 12 jobs from private/jobs.json, sent to one OpenAI-compatible server at one
(concurrency, cache, thinking) setting. Runtime-side settings (MTP on/off, which server)
are whatever the server was started with; `--label` records them.

  python3 -I harness/bench.py --base-url http://127.0.0.1:8003/v1 --model Qwen4-35B-A3B-oQ4e-mtp \
      --label omlx-mtp-on --concurrency 4 --cache warm --thinking on --out runs/<run-id>

What it does
  1. (warm only) prime: one unmeasured request per session (4) so each session's prefix is cached.
  2. send the 12 jobs, keeping exactly C requests in flight, streaming every response.
  3. a background thread samples system memory every second.
  4. write requests.jsonl (one line per job, incl. the reply text) and summary.json.

Cold cells put a random tag at the very start of the system prompt (and a fresh session id),
so nothing can match the prefix cache; `cached_tokens` in the results proves it.
Stdlib only, so it runs with any python3.
"""

import argparse
import hashlib
import json
import queue
import re
import subprocess
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder


# ---------------------------------------------------------------- memory sampler
class MemSampler(threading.Thread):
    """Every second: wired GiB (vm_stat), free % (kern.memorystatus_level), swapouts."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop = [], threading.Event()

    @staticmethod
    def read():
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+)", vm).group(1))
        get = lambda k: int(re.search(rf"{k}:\s+(\d+)", vm).group(1))
        free_pct = int(
            subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout
        )
        return {
            "t": time.time(),
            "wired_gib": get("Pages wired down") * page / 2**30,
            "free_pct": free_pct,
            "swapouts": get("Swapouts"),
        }

    def run(self):
        while not self.stop.is_set():
            self.samples.append(self.read())
            self.stop.wait(1.0)


# ---------------------------------------------------------------- oMLX server log
MTP_RE = re.compile(r"MTP\[\d+\] finish=(\S+) tokens=(\d+) cycles=(\d+).*?accept=(\d+)/(\d+)")


def omlx_log_stats(path, t0, t1):
    """MTP draft acceptance and batch-parking events logged between t0 and t1 (epoch s)."""
    st = {
        "mtp_segments": 0,
        "mtp_tokens": 0,
        "mtp_cycles": 0,
        "drafts_accepted": 0,
        "drafts_proposed": 0,
        "batch_parked_events": 0,
        "batch_activated_events": 0,
    }
    for line in open(path, errors="replace"):
        try:
            ts = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").timestamp()
        except ValueError:
            continue
        if not (t0 <= ts <= t1):
            continue
        m = MTP_RE.search(line)
        if m:
            st["mtp_segments"] += 1
            st["mtp_tokens"] += int(m.group(2))
            st["mtp_cycles"] += int(m.group(3))
            st["drafts_accepted"] += int(m.group(4))
            st["drafts_proposed"] += int(m.group(5))
        elif "Lightning MTP batch parked" in line:
            st["batch_parked_events"] += 1
        elif "Lightning MTP batch activated" in line:
            st["batch_activated_events"] += 1
    st["accept_rate"] = st["drafts_accepted"] / st["drafts_proposed"] if st["drafts_proposed"] else None
    st["tokens_per_cycle"] = st["mtp_tokens"] / st["mtp_cycles"] if st["mtp_cycles"] else None
    return st


# ---------------------------------------------------------------- one streamed request
def stream_chat(base_url, body, headers, timeout=900):
    """POST /chat/completions with stream=True. Returns timings, usage, text."""
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer bench", **headers},
    )
    r = {
        "t_send": time.time(),
        "t_first": None,
        "t_first_content": None,
        "t_last": None,
        "content": "",
        "reasoning": "",
        "tool_calls": 0,
        "finish_reason": None,
        "usage": None,
        "error": None,
    }
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    r["usage"] = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    rs = d.get("reasoning_content") or d.get("reasoning") or ""
                    ct = d.get("content") or ""
                    tc = d.get("tool_calls") or []
                    if rs or ct or tc:
                        now = time.time()
                        r["t_first"] = r["t_first"] or now
                        if ct or tc:
                            r["t_first_content"] = r["t_first_content"] or now
                        r["t_last"] = now
                    r["reasoning"] += rs
                    r["content"] += ct
                    r["tool_calls"] += len(tc)
                    if ch.get("finish_reason"):
                        r["finish_reason"] = ch["finish_reason"]
    except Exception as e:  # recorded, never raised: a failed request is a data point
        r["error"] = f"{type(e).__name__}: {e}"
    r["t_done"] = time.time()
    return r


def metrics(r):
    u = r.get("usage") or {}
    out = u.get("completion_tokens") or 0
    m = {
        "prompt_tokens": u.get("prompt_tokens"),
        "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": out,
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "ttft_s": (r["t_first"] - r["t_send"]) if r["t_first"] else None,
        "ttft_visible_s": (r["t_first_content"] - r["t_send"]) if r["t_first_content"] else None,
        "e2e_s": r["t_done"] - r["t_send"],
    }
    span = (r["t_last"] - r["t_first"]) if r["t_first"] and r["t_last"] else 0
    m["decode_tps"] = (out - 1) / span if out > 1 and span > 0 else None
    # TPOT (time per output token): the mean gap between streamed tokens after the first, = 1000 / decode_tps
    m["tpot_ms"] = 1000 * span / (out - 1) if out > 1 and span > 0 else None
    return m


# ---------------------------------------------------------------- the cell
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="runtime config, e.g. omlx-mtp-on, ollama-baseline")
    ap.add_argument("--concurrency", type=int, choices=[1, 2, 4, 6, 8], required=True)
    ap.add_argument("--cache", choices=["warm", "cold"], required=True)
    ap.add_argument("--thinking", choices=["on", "off"], required=True)
    ap.add_argument("--effort-on", default="high")
    ap.add_argument("--effort-off", default="off")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--jobs", default=str(HERE / "private/jobs.json"))
    ap.add_argument("--limit", type=int, help="only the first N jobs (harness testing)")
    ap.add_argument("--warmup", action="store_true", help="send one short unmeasured request first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-log", help="oMLX server log: adds MTP acceptance for this cell's time window")
    ap.add_argument(
        "--turn-salt",
        help="warm cells: derive each job's turn tag from this salt instead of at random, "
        "so every runtime gets byte-identical prompts (repetitions use different salts)",
    )
    a = ap.parse_args()

    spec = json.loads(Path(a.jobs).read_text())
    jobs = spec["jobs"][: a.limit] if a.limit else spec["jobs"]
    cell = f"{a.label}__c{a.concurrency}-{a.cache}-think{a.thinking}"
    out = Path(a.out) / cell
    out.mkdir(parents=True, exist_ok=True)
    effort = a.effort_on if a.thinking == "on" else a.effort_off
    cell_tag = uuid.uuid4().hex[:8]

    def body(messages, max_tokens, tools=None):
        return {
            "model": a.model,
            "messages": messages,
            "tools": tools or spec["tools"],
            "tool_choice": "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "max_tokens": max_tokens,
            "max_completion_tokens": max_tokens,
            "reasoning_effort": effort,
        }

    def prepare(job):
        """Returns (messages, tools, headers). Cold: a unique tag goes into the FIRST TOOL's description
        as well as the system prompt, because Qwen4's template renders the tool block (~3.4K tokens)
        before the system text; tagging only the system prompt left that block shareable."""
        msgs = json.loads(json.dumps(job["messages"]))
        tools = None
        if a.cache == "cold":
            nonce = uuid.uuid4().hex
            msgs[0]["content"] = f"[bench-nonce {nonce}]\n" + msgs[0]["content"]
            tools = json.loads(json.dumps(spec["tools"]))
            fn = tools[0]["function"]
            fn["description"] = f"[bench-nonce {nonce}] " + (fn.get("description") or "")
            sid = f"bench-cold-{uuid.uuid4().hex[:12]}"
        else:
            # Warm = the session's shared history is cached, the new turn is not. A unique tag at the start
            # of the new turn stops a later cell reusing an earlier cell's identical full prompt, which made
            # some warm cells ~100% cached (exact repeat) and others prefix-only, depending on run order.
            p = job["prefix_messages"]
            tag = (
                hashlib.sha256(f"{a.turn_salt}|{job['id']}".encode()).hexdigest()[:8]
                if a.turn_salt
                else uuid.uuid4().hex[:8]
            )
            msgs[p]["content"] = f"[turn {tag}] " + msgs[p]["content"]
            sid = f"bench-{cell_tag}-{job['session']}"
        return msgs, tools, {"x-session-affinity": sid, "session_id": sid}

    if a.warmup:
        stream_chat(a.base_url, body([{"role": "user", "content": "Say hi."}], 8), {})

    if a.cache == "warm":  # prime each session's prefix: same messages minus the final turn
        primed = set()
        for job in jobs:
            if job["session"] in primed:
                continue
            msgs, tools, hdr = prepare(job)
            prefix = msgs[: job["prefix_messages"]] + [{"role": "user", "content": "Reply with OK."}]
            p = stream_chat(a.base_url, body(prefix, 1, tools), hdr)
            primed.add(job["session"])
            print(
                f"  primed {job['session']}: {p['t_done'] - p['t_send']:.1f}s"
                + (f" ERROR {p['error']}" if p["error"] else "")
            )

    mem = MemSampler()
    mem.start()
    q = queue.Queue()
    for i, job in enumerate(jobs):
        q.put((i, job))
    results = []
    lock = threading.Lock()
    live = open(out / "progress.jsonl", "w")  # one line per finished request, for status.py
    live.write(json.dumps({"event": "start", "t": time.time(), "jobs": len(jobs)}) + "\n")
    live.flush()

    def worker():
        while True:
            try:
                i, job = q.get_nowait()
            except queue.Empty:
                return
            msgs, tools, hdr = prepare(job)
            r = stream_chat(a.base_url, body(msgs, a.max_tokens, tools), hdr)
            rec = {
                "cell": cell,
                "order": i,
                "job": job["id"],
                "session": job["session"],
                "size": job["size"],
                "t_send": r["t_send"],
                "t_done": r["t_done"],
                "finish_reason": r["finish_reason"],
                "tool_calls": r["tool_calls"],
                "error": r["error"],
                **metrics(r),
                "reasoning_text": r["reasoning"],
                "content_text": r["content"],
            }
            with lock:
                results.append(rec)
                live.write(json.dumps({k: v for k, v in rec.items() if not k.endswith("_text")}) + "\n")
                live.flush()
            flag = f" ERROR {r['error']}" if r["error"] else ""
            print(
                f"  {job['id']:<5} ttft {rec['ttft_s'] or 0:6.2f}s  decode {rec['decode_tps'] or 0:6.1f} tok/s  "
                f"out {rec['completion_tokens']:>4}  cached {rec['cached_tokens']}{flag}"
            )

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        for _ in range(a.concurrency):
            ex.submit(worker)
    t1 = time.time()
    mem.stop.set()
    mem.join()

    results.sort(key=lambda x: x["order"])
    with open(out / "requests.jsonl", "w") as fh:
        for rec in results:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    ok = [x for x in results if not x["error"]]
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    s = mem.samples
    summary = {
        "cell": cell,
        "label": a.label,
        "model": a.model,
        "base_url": a.base_url,
        "concurrency": a.concurrency,
        "cache": a.cache,
        "thinking": a.thinking,
        "reasoning_effort": effort,
        "max_tokens": a.max_tokens,
        "jobs": len(jobs),
        "errors": len(results) - len(ok),
        "started": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
        "makespan_s": t1 - t0,
        "total_completion_tokens": sum(x["completion_tokens"] for x in ok),
        "aggregate_tps": sum(x["completion_tokens"] for x in ok) / (t1 - t0),
        "ttft_p50_s": med([x["ttft_s"] for x in ok if x["ttft_s"] is not None]),
        "e2e_p50_s": med([x["e2e_s"] for x in ok]),
        "decode_tps_p50": med([x["decode_tps"] for x in ok if x["decode_tps"]]),
        "tpot_p50_ms": med([x["tpot_ms"] for x in ok if x.get("tpot_ms")]),
        "cached_fraction_mean": (
            sum((x["cached_tokens"] or 0) / x["prompt_tokens"] for x in ok if x["prompt_tokens"]) / len(ok)
        )
        if ok
        else None,
        "hit_cap": sum(x["completion_tokens"] >= a.max_tokens for x in ok),
        "with_tool_calls": sum(x["tool_calls"] > 0 for x in ok),
        "reasoning_tokens_mean": (sum(x["reasoning_tokens"] or 0 for x in ok) / len(ok)) if ok else None,
        "peak_wired_gib": max((m["wired_gib"] for m in s), default=None),
        "min_free_pct": min((m["free_pct"] for m in s), default=None),
        "swapouts": (s[-1]["swapouts"] - s[0]["swapouts"]) if s else None,
    }
    if a.server_log:
        time.sleep(1)  # let the server flush its last lines
        summary["server"] = omlx_log_stats(a.server_log, t0, time.time())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "mem.jsonl").write_text("".join(json.dumps(m) + "\n" for m in s))
    print(
        json.dumps(
            {
                k: (round(v, 2) if isinstance(v, float) else v)
                for k, v in summary.items()
                if k not in ("base_url", "model")
            },
            indent=1,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
