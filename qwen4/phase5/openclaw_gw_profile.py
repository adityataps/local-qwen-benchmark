"""Phase 5b: build an isolated OpenClaw profile (`qwen4bench`) whose gateway runs the bench tasks.

  python3 -I phase5/openclaw_gw_profile.py <base-url> <model> <task-cwd> [--port 19123]

Writes ~/.openclaw-qwen4bench/openclaw.json from the production config, keeping the parts that shape
how the agent works (agents.defaults, tools, session, messages, commands) and dropping everything
that connects it to the outside: channels, bindings, plugins, auth profiles, desktop/talk settings.
All models (primary, compaction, utility, decision) point at one `omlx-bench` provider with no
fallbacks. The gateway binds to loopback on its own port with no auth, and the agent's working
directory is <task-cwd> (reset before every run by the runner); its workspace (bootstrap and memory
files) is ~/.openclaw-qwen4bench/workspace. The production config is only read.
"""

import argparse
import json
from pathlib import Path

PROD = Path.home() / ".openclaw/openclaw.json"
DIR = Path.home() / ".openclaw-qwen4bench"
KEEP = ("agents", "tools", "session", "messages", "commands")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("model")
    ap.add_argument("cwd")
    ap.add_argument("--port", type=int, default=19123)
    a = ap.parse_args()
    prod = json.loads(PROD.read_text())
    m = f"omlx-bench/{a.model}"
    cfg = {k: prod[k] for k in KEEP if k in prod}
    d = cfg["agents"]["defaults"]
    d["model"] = {"primary": m, "fallbacks": []}
    d["compaction"] = {**d.get("compaction", {}), "model": m}
    d["utilityModel"] = {"primary": m, "fallbacks": []}
    d["decisionModel"] = m
    d["workspace"] = str(DIR / "workspace")
    d["cwd"] = a.cwd
    d.pop("systemAgent", None)
    cfg["agents"]["entries"] = {"main": {"models": {m: {"agentRuntime": {"id": "openclaw"}}}}}
    pm = prod["models"]["providers"]["omlx-macstudio"]["models"][0]
    cfg["models"] = {
        "mode": "merge",
        "providers": {
            "omlx-bench": {
                "baseUrl": a.base_url,
                "api": "openai-completions",
                "apiKey": "local-bench",
                "timeoutSeconds": 600,
                "models": [{**pm, "id": a.model, "name": "bench"}],
            }
        },
    }
    cfg["gateway"] = {
        "mode": "local",
        "port": a.port,
        "bind": "loopback",
        "auth": {"mode": "none"},
        "tailscale": {"mode": "off"},
    }
    DIR.mkdir(mode=0o700, exist_ok=True)
    (DIR / "openclaw.json").write_text(json.dumps(cfg, indent=2))
    print(
        f"wrote {DIR / 'openclaw.json'}: model {m} at {a.base_url}, cwd {a.cwd}, gateway 127.0.0.1:{a.port}; "
        f"kept {sorted(cfg)}"
    )


if __name__ == "__main__":
    main()
