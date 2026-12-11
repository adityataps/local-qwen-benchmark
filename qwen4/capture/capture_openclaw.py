"""Phase 2, step 1: capture the exact request OpenClaw sends the local model.

Runs one headless `openclaw agent exec` turn with a per-run config override that
points the real `omlx-macstudio` provider at a fake local server. The fake server
records the request (body + headers) and answers "CAPTURED", so no inference
runs and nothing in ~/.openclaw is changed (the override is not saved, and the
run uses a throwaway state dir).

Output (private/, mode 700):
  openclaw-wire.json      full request body as sent
  openclaw-headers.json   request headers (auth redacted)
  openclaw-envelope.json  system/developer messages + tools (the reusable part)
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the qwen4/ folder
PRIVATE = HERE / "private"
HOME = Path.home()
PROVIDER, MODEL = "omlx-macstudio", "Qwen3.8-Flash-Next-oQ4e-mtp"
WORKSPACE = HOME / ".openclaw/workspace"  # agent `main`
RT = HOME / ".openclaw/runtime/current"

captures = []
# extra `agent exec` flags and an output tag, e.g.: capture_openclaw.py lean --local-model-lean
TAG = sys.argv[1] if len(sys.argv) > 1 else "default"
EXTRA = sys.argv[2:]


class Capture(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):  # /v1/models
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        headers = {
            k: ("<redacted>" if k.lower() in ("authorization", "x-api-key") else v) for k, v in self.headers.items()
        }
        captures.append({"path": self.path, "headers": headers, "body": body})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunk = {
            "id": "chatcmpl-capture",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "CAPTURED"}, "finish_reason": None}],
        }
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        chunk["usage"] = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


def main():
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    state = PRIVATE / "openclaw-capture-state"
    state.mkdir(exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Capture)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    override = {"models": {"providers": {PROVIDER: {"baseUrl": f"http://127.0.0.1:{srv.server_port}/v1"}}}}
    cmd = [
        str(RT / "bin/bun"),
        str(RT / "lib/node_modules/openclaw/openclaw.mjs"),
        "agent",
        "exec",
        "--config-override",
        json.dumps(override),
        "--state-dir",
        str(state),
        "--cwd",
        str(WORKSPACE),
        "--model",
        f"{PROVIDER}/{MODEL}",
        "--timeout",
        "120",
        "--json",
        *EXTRA,
        "Reply with the single word CAPTURED. Do not call tools or change memory or files.",
    ]
    try:
        p = subprocess.run(cmd, env={**os.environ, "NO_COLOR": "1"}, capture_output=True, text=True, timeout=180)
        (PRIVATE / "capture.stdout").write_text(p.stdout)
        (PRIVATE / "capture.stderr").write_text(p.stderr)
        if not captures:
            raise SystemExit(f"no request captured (exit {p.returncode}); see private/capture.stderr")
        c = captures[0]
        (PRIVATE / f"openclaw-wire-{TAG}.json").write_text(json.dumps(c["body"], indent=2, ensure_ascii=False))
        (PRIVATE / f"openclaw-headers-{TAG}.json").write_text(json.dumps(c["headers"], indent=2))
        msgs = c["body"].get("messages", [])
        env = {
            "messages": [m for m in msgs if m.get("role") in ("system", "developer")],
            "tools": c["body"].get("tools", []),
        }
        (PRIVATE / f"openclaw-envelope-{TAG}.json").write_text(json.dumps(env, ensure_ascii=False))
        print("requests captured:", len(captures), "path:", c["path"])
        print("top-level body keys:", sorted(k for k in c["body"] if k not in ("messages", "tools")))
        print("non-message params:", {k: v for k, v in c["body"].items() if k not in ("messages", "tools")})
        print("messages by role:", [m.get("role") for m in msgs])
        print(
            "system chars:",
            sum(len(json.dumps(m.get("content"))) for m in env["messages"]),
            "| tools:",
            len(env["tools"]),
            "| tools json chars:",
            len(json.dumps(env["tools"])),
        )
        print("headers (non-auth):", {k: v for k, v in c["headers"].items() if k.lower() not in ("content-length",)})
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
