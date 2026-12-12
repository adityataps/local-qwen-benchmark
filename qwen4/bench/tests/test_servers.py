"""Tests for bench/servers.py. Nothing here starts a real runtime.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import json
import os
import shutil
import socket
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import servers  # noqa: E402

W = Path("/tmp/bench-test-workdir")


def flag(argv, name):
    """The value after ``name`` in ``argv``."""
    return argv[argv.index(name) + 1]


class ConfigTest(unittest.TestCase):
    def test_the_eight_configs(self):
        """The agreed configs, each with a known runtime and speculation label."""
        self.assertEqual(
            sorted(servers.CONFIGS),
            sorted(
                [
                    "omlx-off",
                    "omlx-lmtp",
                    "omlx-dflash",
                    "mtplx-off",
                    "mtplx-mtp",
                    "mtplx-dflash",
                    "ollama-mtp",
                    "omlx085-lmtp",
                ]
            ),
        )
        for c in servers.CONFIGS.values():
            self.assertIn(c.kind, ("omlx", "mtplx", "ollama"))
            self.assertIn(c.speculation, ("off", "lmtp", "mtp", "dflash"))
            self.assertTrue(c.note)

    def test_shared_settings_everywhere(self):
        """Every config: context 131072, at most 4 requests, a clean environment, offline, never a production port."""
        for c in servers.CONFIGS.values():
            spec = servers.launch_spec(c, W)
            self.assertNotIn(c.port, servers.PRODUCTION_PORTS.values())
            self.assertEqual(spec.env["HF_HUB_OFFLINE"], "1")
            self.assertTrue(set(servers.BASE_ENV) <= set(spec.env))
            extra = set(spec.env) - set(servers.BASE_ENV)
            self.assertTrue(all(k.startswith("OLLAMA_") for k in extra), extra)
            self.assertTrue(all(str(d).startswith(str(W)) for d in spec.cache_dirs))
            if c.kind == "omlx":
                st = json.loads(spec.files[W / "state/model_settings.json"])["models"][servers.OMLX_MODEL]
                self.assertEqual(st["max_context_window"], 131072)
                self.assertEqual(flag(spec.argv, "--max-concurrent-requests"), "4")
            elif c.kind == "mtplx":
                self.assertEqual(flag(spec.argv, "--context-window"), "131072")
            else:
                self.assertEqual((spec.env["OLLAMA_CONTEXT_LENGTH"], spec.env["OLLAMA_NUM_PARALLEL"]), ("131072", "4"))

    def test_omlx_speculation_settings(self):
        """off: no MTP; lmtp: MTP; dflash: DFlash with the shared drafter and MTP off (they exclude each other)."""

        def st(name):
            spec = servers.launch_spec(servers.CONFIGS[name], W)
            return json.loads(spec.files[W / "state/model_settings.json"])["models"][servers.OMLX_MODEL]

        self.assertFalse(st("omlx-off")["mtp_enabled"])
        self.assertTrue(st("omlx-lmtp")["mtp_enabled"])
        self.assertTrue(st("omlx085-lmtp")["mtp_enabled"])
        d = st("omlx-dflash")
        self.assertEqual((d["mtp_enabled"], d["dflash_enabled"]), (False, True))
        self.assertEqual(d["dflash_draft_model"], str(servers.DRAFTER_DIR))
        self.assertIn("omlx-085", servers.launch_spec(servers.CONFIGS["omlx085-lmtp"], W).argv[0])
        self.assertIn("omlx-086rc1", servers.launch_spec(servers.CONFIGS["omlx-dflash"], W).argv[0])
        spec = servers.launch_spec(servers.CONFIGS["omlx-off"], W)
        self.assertEqual(spec.links, {W / "models" / servers.OMLX_MODEL: servers.OMLX_MODEL_DIR})
        self.assertEqual(flag(spec.argv, "--paged-ssd-cache-dir"), str(W / "cache"))

    def test_mtplx_speculation_and_scheduler(self):
        """off uses ar_batch and no MTP head; mtp and dflash use the default scheduler."""
        off = servers.launch_spec(servers.CONFIGS["mtplx-off"], W).argv
        self.assertEqual((flag(off, "--speculation"), flag(off, "--scheduler-mode")), ("off", "ar_batch"))
        self.assertIn("--no-mtp", off)
        for name, mode in (("mtplx-mtp", "mtp"), ("mtplx-dflash", "block-drafter")):
            argv = servers.launch_spec(servers.CONFIGS[name], W).argv
            self.assertEqual(flag(argv, "--speculation"), mode)
            self.assertNotIn("--scheduler-mode", argv)
        self.assertEqual(flag(off, "--ssd-session-cache-dir"), str(W / "session-bank"))

    def test_ollama_environment(self):
        """f16 KV cache, flash attention, model kept loaded, store never pruned, its own port."""
        env = servers.launch_spec(servers.CONFIGS["ollama-mtp"], W).env
        self.assertEqual(env["OLLAMA_KV_CACHE_TYPE"], "f16")
        self.assertEqual(env["OLLAMA_FLASH_ATTENTION"], "1")
        self.assertEqual(env["OLLAMA_KEEP_ALIVE"], "-1")
        self.assertEqual(env["OLLAMA_NOPRUNE"], "1")
        self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11435")

    def test_version_number(self):
        """The version is the last version number printed, whatever surrounds it."""
        for printed, want in (
            ("0.8.6rc1", "0.8.6rc1"),
            ("mtplx 3.0.0", "3.0.0"),
            ("Warning: could not connect to a running Ollama instance\\nWarning: client version is 0.40.22", "0.40.22"),
            ("no version here", None),
        ):
            argv = [sys.executable, "-c", f"print({printed!r})"]
            self.assertEqual(servers._version(argv, dict(servers.BASE_ENV)), want, printed)

    def test_unknown_kind(self):
        """An unknown runtime kind is refused."""
        with self.assertRaises(ValueError):
            servers.launch_spec(servers.Config("x", "vllm", "off", Path("/x")), W)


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
            self.rfile.read(int(self.headers["Content-Length"]))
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


class ServerTest(unittest.TestCase):
    """Server against the fake server script: a real process, real HTTP, nothing of the real runtimes."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.script = self.dir / "fake_server.py"
        self.script.write_text(FAKE)
        self.port = free_port()
        self.cfg = servers.Config("fake", "omlx", "off", self.dir, port=self.port, note="test")
        self.work = self.dir / "work"

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def server(self, **env):
        """A Server for the fake, with extra FAKE_* settings."""
        cache = self.work / "cache"
        launch = servers.Launch(
            argv=[sys.executable, "-I", str(self.script), str(self.port)],
            env={**servers.BASE_ENV, "FAKE_CACHE": str(cache), "FAKE_CHILD_PID": str(self.dir / "child.pid"), **env},
            files={self.work / "state/settings.json": "{}"},
            cache_dirs=[cache],
            model=None,
        )
        return servers.Server(self.cfg, workdir=self.work, launch=launch)

    def child_pid(self):
        """The fake's child process id, once it has written it."""
        for _ in range(50):
            if (self.dir / "child.pid").exists():
                return int((self.dir / "child.pid").read_text())
            time.sleep(0.1)
        self.fail("the fake never started its child")

    def test_start_check_stop(self):
        """Ready, model id read from /v1/models, load check and warm-up pass; stop records and deletes caches."""
        with self.server().start(quiet_production=False) as srv:
            self.assertEqual(srv.runtime.model, "fake-model")
            self.assertTrue((self.work / "state/settings.json").exists())
            srv.load_check()
            srv.warm_up()
            self.assertGreater(srv.log_offset(), -1)
            child = self.child_pid()
        info = json.loads((self.work / "server.json").read_text())
        self.assertTrue(info["load_check"]["passed"])
        self.assertEqual([(r["concurrency"], r["ok"]) for r in info["warm_up"]], [(1, 1), (2, 2), (4, 4)])
        self.assertEqual(info["stop"], "terminated")
        self.assertGreaterEqual(info["cache_bytes"][str(self.work / "cache")], 65536)
        self.assertFalse((self.work / "cache").exists())
        self.assertNotIn("SECRET", (self.work / "server.json").read_text())  # never any reply text
        time.sleep(0.2)
        self.assertFalse(alive(child), "the server's child process outlived stop()")

    def test_wrong_answer(self):
        """A load check that doesn't answer 1591 raises, and records the failure."""
        with self.server(FAKE_ANSWER="42").start(quiet_production=False) as srv:
            with self.assertRaises(servers.ServerError):
                srv.load_check()
        self.assertFalse(json.loads((self.work / "server.json").read_text())["load_check"]["passed"])

    def test_exits_before_ready(self):
        """A server that exits during startup raises, naming the log."""
        with self.assertRaisesRegex(servers.ServerError, "exited with 3"):
            self.server(FAKE_EXIT="1").start(quiet_production=False)

    def test_not_ready_in_time(self):
        """A server that never answers is stopped and raises."""
        srv = self.server()
        srv.launch.ready_path = "/never"  # the fake answers every GET with 200, so point at a closed port
        srv.cfg = servers.Config("fake", "omlx", "off", self.dir, port=free_port())
        with self.assertRaisesRegex(servers.ServerError, "wasn't ready"):
            srv.start(quiet_production=False, ready_timeout_s=3)
        self.assertIsNotNone(srv.proc.returncode)

    def test_kill_after_term_ignored(self):
        """A server that ignores SIGTERM is killed after the timeout."""
        srv = self.server(FAKE_IGNORE_TERM="1").start(quiet_production=False)
        srv.stop(timeout_s=1)
        self.assertEqual(json.loads((self.work / "server.json").read_text())["stop"], "killed")

    def test_busy_port_and_used_folder(self):
        """Nothing starts on a busy port or in a used working folder."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", self.port))
            s.listen()
            with self.assertRaisesRegex(servers.ServerError, "busy"):
                self.server().start(quiet_production=False)
        self.work.mkdir(parents=True)
        (self.work / "server.log").write_text("old")
        with self.assertRaisesRegex(servers.ServerError, "already used"):
            self.server().start(quiet_production=False)
        self.assertFalse((self.dir / "child.pid").exists())

    def test_production_must_be_quiet(self):
        """With quiet_production on, a listener on a production port blocks the start."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            busy = s.getsockname()[1]
            old = servers.PRODUCTION_PORTS
            servers.PRODUCTION_PORTS = {"pretend production": busy}
            try:
                with self.assertRaisesRegex(servers.ServerError, "production is up"):
                    self.server().start()
            finally:
                servers.PRODUCTION_PORTS = old


if __name__ == "__main__":
    unittest.main()
