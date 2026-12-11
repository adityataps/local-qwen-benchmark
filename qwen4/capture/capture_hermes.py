"""Phase 2 for Hermes: build Hermes's real request envelope (system prompt + tools) offline.

  python3 -I capture/capture_hermes.py [--platform discord]

Uses Hermes's own prompt-inspection agent (hermes_cli.prompt_size._build_inspection_agent): an offline
AIAgent with a dummy key and URL, whose toolsets resolve the way the gateway resolves them, so the
system prompt and tools match a live session on that platform. No inference, no network, no config edits.
Writes private/hermes-envelope-<platform>.json and compares the system prompt's size with the
most recent stored one for that platform (~/.hermes/state.db, read-only).
"""

import argparse
import json
import sqlite3
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
H = Path.home() / ".hermes"
CODE = r"""import json, sys
sys.path.insert(0, str(__import__("pathlib").Path.home() / ".hermes/hermes-agent"))
import hermes_bootstrap
from hermes_cli.prompt_size import _build_inspection_agent
from agent.system_prompt import build_system_prompt
a = _build_inspection_agent(sys.argv[1])
cfg = __import__("hermes_cli.config", fromlist=["load_config"]).load_config()
json.dump({"platform": sys.argv[1], "reasoning_effort": (cfg.get("agent") or {}).get("reasoning_effort"),
           "messages": [{"role": "system", "content": build_system_prompt(a)}], "tools": a.tools},
          open(sys.argv[2], "w"), ensure_ascii=False)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="discord")
    a = ap.parse_args()
    out = HERE / f"private/hermes-envelope-{a.platform}.json"
    out.parent.mkdir(exist_ok=True, mode=0o700)
    py = next((H / "tools").glob("python-*/bin/python3"))
    subprocess.run(
        [str(py), "-I", "-c", CODE, a.platform, str(out)], cwd=H / "hermes-agent", check=True, stdout=subprocess.DEVNULL
    )
    env = json.loads(out.read_text())
    sys_chars = len(env["messages"][0]["content"])
    print(
        f"platform {a.platform}: system prompt {sys_chars} chars, {len(env['tools'])} tools "
        f"({len(json.dumps(env['tools']))} chars), reasoning_effort {env['reasoning_effort']}"
    )
    print("tools:", " ".join(sorted(t["function"]["name"] for t in env["tools"])))
    db = sqlite3.connect(f"file:{H / 'state.db'}?mode=ro", uri=True)
    row = db.execute(
        """SELECT length(p.prompt), datetime(s.started_at,'unixepoch','localtime') FROM sessions s
                        JOIN system_prompts p ON p.hash = s.system_prompt_hash WHERE s.source = ?
                        ORDER BY s.started_at DESC LIMIT 1""",
        (a.platform,),
    ).fetchone()
    if row:
        print(f"latest stored {a.platform} system prompt: {row[0]} chars (session started {row[1]})")
    print("wrote", out)


if __name__ == "__main__":
    main()
