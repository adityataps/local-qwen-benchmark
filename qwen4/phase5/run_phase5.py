"""Phase 5: run the same real tasks through Hermes and OpenClaw against one server, and score them.

  python3 -I phase5/run_phase5.py --run-id <id> [--reps 3] [--tasks t1,t5] [--agents hermes,openclaw]
        [--base-url http://127.0.0.1:8003/v1] [--model Qwen4-35B-A3B-oQ4e-mtp] [--server-log PATH]

Each run gets a fresh copy of its fixture under runs/phase5/<id>/r<rep>/<agent>__<task>/work and is
scored by check.py. One unscored warm-up task per agent runs first. Runs are sequential; agent order
alternates by task and repetition. Results append to runs/phase5/<id>/results.jsonl.

OpenClaw: `openclaw agent exec` with an unsaved --config-override that adds the `omlx-bench` provider
and points its helper models (compaction, utility, decision) at the same model, with no fallbacks.
Hermes: the `qwen4bench` profile, set by hermes_profile.py to the same server with no fallbacks.
With --server-log, each run's requests are counted from the server log: oMLX lines by time window,
MTPLX lines (JSON, no timestamps) by the part of the log written during the run.
"""

import argparse
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = HERE.parent
FIX = HERE / "fixtures"
TASKS = json.loads((HERE / "tasks.json").read_text())
HERMES_DB = Path.home() / ".hermes/profiles/qwen4bench/state.db"
GW_DIR = Path.home() / ".openclaw-qwen4bench"  # OpenClaw bench profile (openclaw_gw_profile.py)
GW_CWD = Q / "runs/phase5/gw-cwd"  # the bench gateway agent's fixed working directory
TIMEOUT = 600


def openclaw_override(base_url, model):
    m = f"omlx-bench/{model}"
    prov = {
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": "local-bench",
        "timeoutSeconds": TIMEOUT,
        "models": [
            {
                "id": model,
                "name": "bench",
                "api": "openai-completions",
                "reasoning": True,
                "input": ["text"],
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "contextWindow": 65536,
                "contextTokens": 65536,
                "maxTokens": 16384,
                "compat": {"sendSessionAffinityHeaders": True},
            }
        ],
    }
    return {
        "models": {"providers": {"omlx-bench": prov}},
        "agents": {
            "defaults": {
                "model": {"primary": m, "fallbacks": []},
                "compaction": {"model": m},
                "utilityModel": {"primary": m, "fallbacks": []},
                "decisionModel": m,
            }
        },
    }


def run_openclaw(prompt, work, out, a):
    cmd = [
        "openclaw",
        "agent",
        "exec",
        "--config-override",
        json.dumps(openclaw_override(a.base_url, a.model)),
        "--model",
        f"omlx-bench/{a.model}",
        "--thinking",
        "medium",
        "--cwd",
        str(work),
        "--timeout",
        str(TIMEOUT),
        "--json",
        prompt,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT + 60)
    (out / "agent.json").write_text(p.stdout)
    (out / "agent.err").write_text(p.stderr)
    try:
        d = json.loads(p.stdout)
    except ValueError:
        return {"rc": p.returncode, "final": "", "error": "no JSON output"}
    u = d.get("usage") or {}
    ts = d.get("toolSummary") or {}
    return {
        "rc": p.returncode,
        "final": d.get("final") or "",
        "ok": d.get("ok"),
        "status": d.get("status"),
        "provider": d.get("provider"),
        "model": d.get("model"),
        "model_calls": d.get("assistantTurns"),
        "input": u.get("input"),
        "cache_read": u.get("cacheRead"),
        "output": u.get("output"),
        "reasoning": u.get("reasoningTokens"),
        "tool_calls": ts.get("calls"),
        "tool_failures": ts.get("failures"),
        "tools": ts.get("tools"),
    }


def run_openclaw_gw(prompt, work, out, a):
    """OpenClaw through a running bench gateway (`openclaw --profile qwen4bench gateway run`), new session per run."""
    import uuid

    cmd = [
        "openclaw",
        "--profile",
        "qwen4bench",
        "agent",
        "--agent",
        "main",
        "--session-id",
        str(uuid.uuid4()),
        "--thinking",
        "medium",
        "--timeout",
        str(TIMEOUT),
        "--json",
        "-m",
        prompt,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT + 60, cwd="/tmp")
    (out / "agent.json").write_text(p.stdout)
    (out / "agent.err").write_text(p.stderr)
    t = p.stdout
    try:
        d = json.loads(t[t.find("{") : t.rfind("}") + 1])
    except ValueError:
        return {"rc": p.returncode, "final": "", "error": "no JSON output"}
    r = d.get("result") if isinstance(d.get("result"), dict) else d
    meta = r.get("meta") or {}
    am = meta.get("agentMeta") or {}
    u = am.get("usage") or r.get("usage") or {}
    pay = r.get("payloads") or []
    final = r.get("final") or "\n".join(x.get("text") or "" for x in pay if isinstance(x, dict))
    ts = r.get("toolSummary") or meta.get("toolSummary") or {}
    return {
        "rc": p.returncode,
        "final": final,
        "ok": d.get("status", "ok") in ("ok", "completed"),
        "status": d.get("status"),
        "provider": am.get("provider") or r.get("provider"),
        "model": am.get("model") or r.get("model"),
        "model_calls": r.get("assistantTurns") or am.get("assistantTurns"),
        "input": u.get("input"),
        "cache_read": u.get("cacheRead"),
        "output": u.get("output"),
        "reasoning": u.get("reasoningTokens"),
        "tool_calls": ts.get("calls"),
        "tool_failures": ts.get("failures"),
        "tools": ts.get("tools"),
    }


def reset_gw(fixture):
    """Fresh copy of the fixture in the gateway's working dir, and the bench workspace back to its seed."""
    for d, src in ((GW_CWD, FIX / fixture), (GW_DIR / "workspace", GW_DIR / "workspace-seed")):
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(src, d)


def hermes_tools(session_id):
    if not session_id or not HERMES_DB.exists():
        return None, None, None
    db = sqlite3.connect(f"file:{HERMES_DB}?mode=ro", uri=True)
    rows = db.execute("SELECT role, content, tool_name FROM messages WHERE session_id = ?", (session_id,)).fetchall()
    tool_rows = [r for r in rows if r[0] == "tool"]
    fails = 0
    for _, content, _ in tool_rows:
        try:
            c = json.loads(content or "{}")
            fails += isinstance(c, dict) and bool(c.get("error"))
        except ValueError:
            pass
    return len(tool_rows), fails, sorted({r[2] for r in tool_rows if r[2]})


def run_hermes(prompt, work, out, a):
    usage = out / "usage.json"
    cmd = ["hermes", "-p", "qwen4bench", "-z", prompt, "--in", str(work), "--usage-file", str(usage)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        rc, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, stdout, stderr = (
            "timeout",
            (e.stdout or b"").decode(errors="replace"),
            (e.stderr or b"").decode(errors="replace"),
        )
    (out / "agent.out").write_text(stdout)
    (out / "agent.err").write_text(stderr)
    u = json.loads(usage.read_text()) if usage.exists() else {}
    calls, fails, tools = hermes_tools(u.get("session_id"))
    aux = u.get("auxiliary") or {}
    return {
        "rc": rc,
        "final": stdout.strip(),
        "ok": u.get("completed") and not u.get("failed"),
        "status": u.get("turn_exit_reason"),
        "provider": u.get("provider"),
        "model": u.get("model"),
        "model_calls": u.get("api_calls"),
        "aux_calls": aux.get("api_calls"),
        "input": u.get("input_tokens"),
        "cache_read": u.get("cache_read_tokens"),
        "output": u.get("output_tokens"),
        "reasoning": u.get("reasoning_tokens"),
        "tool_calls": calls,
        "tool_failures": fails,
        "tools": tools,
    }


LOGLINE = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ - omlx\.server - INFO - Chat completion: .*?(\d+) tokens in .*?prompt: (\d+), finish_reason=(\w+)"
)


def log_size(log):
    return Path(log).stat().st_size if log and Path(log).exists() else 0


def server_requests(log, t0, t1, start=0):
    """Requests the server logged during one run: oMLX lines inside [t0, t1], MTPLX generation events
    written after byte offset `start` (the log size when the run began)."""
    if not log or not Path(log).exists():
        return None
    n = prompt = gen = 0
    reasons = {}
    pos = 0
    with open(log, "rb") as fh:
        for raw in fh:
            here, pos = pos, pos + len(raw)
            line = raw.decode(errors="replace")
            m = LOGLINE.match(line)
            if m:
                t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").timestamp()
                if not t0 - 1 <= t <= t1 + 1:
                    continue
                g, p_, why = int(m[2]), int(m[3]), m[4]
            elif here >= start and '"mtplx_openai_generation"' in line and line.startswith("{"):
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                g, p_, why = ev.get("completion_tokens") or 0, ev.get("prompt_tokens") or 0, ev.get("finish_reason")
            else:
                continue
            n += 1
            gen += g
            prompt += p_
            reasons[why] = reasons.get(why, 0) + 1
    return {"requests": n, "prompt_tokens": prompt, "gen_tokens": gen, "finish": reasons}


def one(agent, task_id, prompt, fixture, rep, a, root):
    out = root / f"r{rep}" / f"{agent}__{task_id}"
    if out.exists():
        shutil.rmtree(out)
    work = out / "work"
    runner = {"hermes": run_hermes, "openclaw": run_openclaw, "openclaw-gw": run_openclaw_gw}[agent]
    out.mkdir(parents=True)
    if agent == "openclaw-gw":
        reset_gw(fixture)
    else:
        shutil.copytree(FIX / fixture, work)
    log0 = log_size(a.server_log)
    t0 = time.time()
    try:
        r = runner(prompt, GW_CWD if agent == "openclaw-gw" else work, out, a)
    except subprocess.TimeoutExpired:
        r = {"rc": "timeout", "final": ""}
    t1 = time.time()
    if agent == "openclaw-gw":
        shutil.copytree(GW_CWD, work, ignore=shutil.ignore_patterns("__pycache__"))
    (out / "answer.txt").write_text(r.get("final") or "")
    verdict = {"pass": None, "why": "warm-up (not scored)"}
    if task_id != "warmup":
        v = subprocess.run(
            [sys.executable, "-I", str(HERE / "check.py"), task_id, str(work), str(out / "answer.txt")],
            capture_output=True,
            text=True,
        )
        verdict = (
            json.loads(v.stdout) if v.stdout.strip() else {"pass": False, "why": f"checker failed: {v.stderr[-200:]}"}
        )
    rec = {
        "rep": rep,
        "agent": agent,
        "task": task_id,
        "pass": verdict["pass"],
        "why": verdict["why"],
        "wall_s": round(t1 - t0, 1),
        "start": round(t0, 1),
        "end": round(t1, 1),
        **{k: v for k, v in r.items() if k != "final"},
        "server": server_requests(a.server_log, t0, t1, log0),
    }
    with open(root / "results.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    srv = rec["server"] or {}
    print(
        f"{datetime.now():%F %T} r{rep} {agent:<8} {task_id:<6} {'PASS' if rec['pass'] else ('----' if rec['pass'] is None else 'FAIL')} "
        f"{rec['wall_s']:>6.1f}s calls {r.get('model_calls')} tools {r.get('tool_calls')}/{r.get('tool_failures')} "
        f"think {r.get('reasoning')} srv {srv.get('requests', '-')} via {r.get('provider')}  {verdict['why'][:90]}",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--agents", default="hermes,openclaw")
    ap.add_argument("--base-url", default="http://127.0.0.1:8003/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B-oQ4e-mtp")
    ap.add_argument("--server-log", default="")
    ap.add_argument("--no-warmup", action="store_true")
    a = ap.parse_args()
    root = Q / "runs/phase5" / a.run_id
    root.mkdir(parents=True, exist_ok=True)
    agents = a.agents.split(",")
    tasks = [t for t in TASKS["tasks"] if not a.tasks or t["id"] in a.tasks.split(",")]
    print(
        f"{datetime.now():%F %T} == phase5 {a.run_id}: {len(tasks)} tasks x {agents} x {a.reps} reps on {a.base_url} ({a.model})",
        flush=True,
    )
    if "hermes" in agents:
        subprocess.run(
            [sys.executable, "-I", str(HERE / "hermes_profile.py"), a.base_url, a.model],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    if not a.no_warmup:
        w = TASKS["warmup"]
        for ag in agents:
            one(ag, "warmup", w["prompt"], w["fixture"], 0, a, root)
    for rep in range(1, a.reps + 1):
        for i, t in enumerate(tasks):
            order = agents if (i + rep) % 2 == 0 else agents[::-1]
            for ag in order:
                one(ag, t["id"], t["prompt"], t["fixture"], rep, a, root)
    print(f"{datetime.now():%F %T} == phase5 {a.run_id}: finished", flush=True)


if __name__ == "__main__":
    main()
