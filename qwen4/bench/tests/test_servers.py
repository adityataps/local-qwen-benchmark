"""Tests for bench/servers.py. Nothing here starts a real runtime.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import json
import shutil
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for fakes

from bench import servers  # noqa: E402
from fakes import FAKE, alive, free_port  # noqa: E402

W = Path("/tmp/bench-test-workdir")


def flag(argv, name):
    """The value after ``name`` in ``argv``."""
    return argv[argv.index(name) + 1]


class ConfigTest(unittest.TestCase):
    def test_the_configs(self):
        """The agreed configs (eight from 2026-12-12, five added 2026-12-13), each with a known runtime and
        speculation label, and each added one ``like`` an earlier config."""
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
                    "ollama-dflash",
                    "omlx086rc2-lmtp",
                    "omlx086rc2-dflash",
                    "mtplx301-mtp",
                    "mtplx301-dflash",
                ]
            ),
        )
        for c in servers.CONFIGS.values():
            if c.like:
                self.assertIn(c.like, servers.CONFIGS)
                self.assertEqual(servers.CONFIGS[c.like].kind, c.kind)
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

    def test_ollama_model_per_config(self):
        """Each Ollama config requests its own model tag; the DFlash2 one asks for the NVFP4 DFlash2 build."""
        self.assertEqual(servers.launch_spec(servers.CONFIGS["ollama-mtp"], W).model, "qwen4:35b-a3b")
        self.assertEqual(servers.launch_spec(servers.CONFIGS["ollama-dflash"], W).model, "qwen4:35b-a3b-dflash2-nvfp4")

    def test_added_versions(self):
        """The 2026-12-13 configs run the new installs with the same settings as the configs they're like."""
        for name in ("omlx086rc2-lmtp", "omlx086rc2-dflash", "mtplx301-mtp", "mtplx301-dflash"):
            new, old = servers.CONFIGS[name], servers.CONFIGS[servers.CONFIGS[name].like]
            self.assertNotEqual(new.install, old.install)
            self.assertEqual((new.model_settings, new.args), (old.model_settings, old.args), name)
            self.assertIn(new.install.name, servers.launch_spec(new, W).argv[0])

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
