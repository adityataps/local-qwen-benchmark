"""Shared test fakes: a stand-in OpenAI-style server script, and helpers. Not a test module."""

import os
import socket
import textwrap

FAKE = textwrap.dedent(
    """
    # A stand-in OpenAI-style server. Settings come from FAKE_* environment variables.
    import json, os, signal, subprocess, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    if os.environ.get("FAKE_EXIT"):
        sys.exit(3)
    if os.environ.get("FAKE_IGNORE_TERM"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen(["sleep", "300"])  # a child process, like a runtime's worker
    open(os.environ["FAKE_CHILD_PID"], "w").write(str(child.pid))
    open(os.path.join(os.environ["FAKE_CACHE"], "block.bin"), "wb").write(b"x" * 65536)
    answer = os.environ.get("FAKE_ANSWER", "1591 SECRET-REPLY")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": "fake-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if b"FAIL-ME" in body:  # lets a test make chosen requests fail with HTTP 400
                self.send_response(400)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in (
                {"choices": [{"delta": {"content": answer}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
            ):
                self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\\n\\n")
            self.wfile.write(b"data: [DONE]\\n\\n")

    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
    """
)


def free_port():
    """A port nothing listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(pid):
    """True if process ``pid`` exists."""
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
