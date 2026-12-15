"""Tests for bench/units.py, against the fake server process. Never reads private/.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for fakes

from bench import client, servers, units, workloads  # noqa: E402
from fakes import FAKE, free_port  # noqa: E402

# Every 10 ms: a unit against the fake server lasts only milliseconds, and a slower fake can miss its window.
FAKE_MACMON = ["sh", "-c", 'while :; do echo \'{"all_power": 30.0, "sys_power": 50.0}\'; sleep 0.01; done']


def req(job, max_tokens=8):
    """A short request with a stable job id."""
    return client.Request(job, [{"role": "user", "content": "hi"}], max_tokens, "off", timeout_s=30)


class UnitsTest(unittest.TestCase):
    """run_phase and run_unit end to end, with the fake server standing in for a runtime."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.saved = (units.RUNS, units.RESULTS, units.MACMON_COMMAND, servers.SERVERS_DIR, servers.launch_spec)
        units.RUNS, units.RESULTS = self.dir / "runs", self.dir / "results"
        units.MACMON_COMMAND = FAKE_MACMON
        servers.SERVERS_DIR = self.dir / "servers"
        script = self.dir / "fake_server.py"
        script.write_text(FAKE)
        port = free_port()
        servers.CONFIGS["fake"] = servers.Config("fake", "omlx", "off", self.dir, port=port, note="test")
        test_dir = self.dir

        def fake_launch(cfg, workdir):
            return servers.Launch(
                argv=[sys.executable, "-I", str(script), str(port)],
                env={
                    **servers.BASE_ENV,
                    "FAKE_CACHE": str(workdir / "cache"),
                    "FAKE_CHILD_PID": str(test_dir / "child.pid"),
                },
                cache_dirs=[workdir / "cache"],
                model="fake-model",
            )

        servers.launch_spec = fake_launch
        self.saved_workload = units._workload

    def tearDown(self):
        units.RUNS, units.RESULTS, units.MACMON_COMMAND, servers.SERVERS_DIR, servers.launch_spec = self.saved
        units._workload = self.saved_workload
        servers.CONFIGS.pop("fake", None)
        shutil.rmtree(self.dir, ignore_errors=True)

    def batches_workload(self, unit):
        """Two batches of two requests, like a c2 decode cell."""
        k = unit.key
        return "batches", [[req(f"{k}/b0/{i}") for i in range(2)], [req(f"{k}/b1/{i}") for i in range(2)]]

    def test_phase_runs_resumes_and_keeps_text_out(self):
        """Units finish with done markers and committed summaries; replies stay in runs/; a rerun skips them."""
        units._workload = self.batches_workload
        out = units.run_phase("fake", "decode", 1, cells=["c1-high", "c2-high"], quiet_production=False)
        self.assertEqual(out["done"], ["fake/decode/c1-high/r1", "fake/decode/c2-high/r1"])
        self.assertFalse(out["stopped"])
        for key in out["done"]:
            u = units.RUNS / key
            self.assertTrue((u / "done").exists())
            committed = (units.RESULTS / f"{key}.json").read_text()
            self.assertNotIn("SECRET", committed)
            self.assertIn("SECRET", (u / "replies.jsonl").read_text())  # replies are kept, in runs/ only
            s = json.loads(committed)
            self.assertEqual((s["counts"]["measured"], s["counts"]["ok"]), (4, 4))
            self.assertEqual(s["totals"]["completion_tokens"], 12)
            machine = (u / "machine.jsonl").read_text() if (u / "machine.jsonl").exists() else "<no machine.jsonl>"
            self.assertGreater(s["machine"]["samples"], 0, f"window {s['window']}; machine.jsonl: {machine[:600]}")
            if shutil.which("footprint"):  # process sampling needs macOS's footprint tool
                self.assertIn("server", s["process"])
                rows = [json.loads(x) for x in (u / "process.jsonl").read_text().splitlines()]
                # The server (fake server + its child, 2 processes) is this process's child but counts only
                # as "server". The client keeps itself and the fake macmon (a shell and its sleep): at most 4,
                # where counting the server too would give 5 or more.
                self.assertEqual({r["server"]["pids"] for r in rows}, {2})
                self.assertLessEqual(max(r["client"]["pids"] for r in rows), 4)
            self.assertEqual(s["server"]["workdir"], str(Path(out["server"]).relative_to(servers.SERVERS_DIR)))
            self.assertEqual(len(s["requests"]), 4)
        self.assertEqual(set(units.durations()), set(out["done"]))
        status = json.loads(units.status_file().read_text())
        self.assertEqual((status["unit_requests"], status["unit_expected"]), (4, 4))
        info = json.loads((Path(out["server"]) / "server.json").read_text())
        self.assertTrue(info["caches_deleted"])

        table = units.phase_table("fake", "decode", 1)
        self.assertEqual([(r["cell"], r["ok"]) for r in table], [("c1-high", "4/4"), ("c2-high", "4/4")])
        text = units.format_table(table)
        self.assertIn("decode tok/s", text)
        self.assertEqual(len(text.splitlines()), 4)  # heading, rule, two rows
        self.assertEqual(units.format_table([]), "(no finished units)")

        again = units.run_phase("fake", "decode", 1, cells=["c1-high", "c2-high"], quiet_production=False)
        self.assertEqual((again["done"], len(again["skipped"]), again["server"]), ([], 2, None))

    def test_agent_conversations(self):
        """Agent units run conversations: primes are recorded but counted apart from measured turns."""

        def convs(unit):
            k = unit.key
            return "conversations", [
                workloads.Conversation(f"s{i}", req(f"{k}/s{i}/prime", 1), [req(f"{k}/s{i}/t{j}") for j in range(2)])
                for i in range(2)
            ]

        units._workload = convs
        out = units.run_phase("fake", "agent", 1, cells=["openclaw-c2-off"], quiet_production=False)
        s = json.loads((units.RESULTS / f"{out['done'][0]}.json").read_text())
        self.assertEqual((s["counts"]["measured"], s["counts"]["primes"], s["counts"]["primes_ok"]), (4, 2, 2))

    def test_stop_file(self):
        """With STOP present, the phase stops before its first unit and the server is stopped."""
        units._workload = self.batches_workload
        units.stop_file().parent.mkdir(parents=True)
        units.stop_file().touch()
        out = units.run_phase("fake", "decode", 1, cells=["c1-high"], quiet_production=False)
        self.assertTrue(out["stopped"])
        self.assertEqual(out["done"], [])
        self.assertIsNotNone(json.loads((Path(out["server"]) / "server.json").read_text()).get("stopped_at"))

    def test_all_requests_failed_is_not_done(self):
        """A unit whose measured requests all fail keeps its files but gets no done, and the phase raises."""

        def failing(unit):
            bad = client.Request(f"{unit.key}/b0/0", [{"role": "user", "content": "FAIL-ME"}], 8, "off", timeout_s=30)
            return "batches", [[bad]]

        units._workload = failing
        u = units.units("fake", "decode", 1, ["c1-high"])[0]
        with self.assertRaises(units.UnitFailed):
            units.run_phase("fake", "decode", 1, cells=["c1-high"], quiet_production=False)
        self.assertFalse(u.done)
        self.assertTrue((u.dir / "requests.jsonl").exists())
        self.assertEqual(json.loads(u.summary_path.read_text())["counts"]["errors"], {"http": 1})

    @unittest.skipUnless(shutil.which("footprint"), "needs macOS's footprint tool")
    def test_dashboard_process_sampled(self):
        """A live pid in runs/v2/dashboard.pid is sampled as "dashboard"; a dead one is ignored."""
        units._workload = self.batches_workload
        sleeper = subprocess.Popen(["sleep", "60"])
        try:
            units.RUNS.mkdir(parents=True, exist_ok=True)
            (units.RUNS / "dashboard.pid").write_text(f"{sleeper.pid}\n")
            units.run_phase("fake", "decode", 1, cells=["c1-high"], quiet_production=False)
            u = units.units("fake", "decode", 1, ["c1-high"])[0]
            self.assertIn("dashboard", json.loads(u.summary_path.read_text())["process"])
        finally:
            sleeper.kill()
            sleeper.wait()
        self.assertIsNone(units.dashboard_pid())

    def test_unfinished_unit_set_aside(self):
        """A unit folder without done is moved aside and the unit runs again from the start."""
        units._workload = self.batches_workload
        u = units.units("fake", "decode", 1, ["c1-high"])[0]
        u.dir.mkdir(parents=True)
        (u.dir / "requests.jsonl").write_text("partial\n")
        units.run_phase("fake", "decode", 1, cells=["c1-high"], quiet_production=False)
        self.assertTrue(u.done)
        aside = list(u.dir.parent.glob("r1.aborted-*"))
        self.assertEqual(len(aside), 1)
        self.assertEqual((aside[0] / "requests.jsonl").read_text(), "partial\n")


class PureTest(unittest.TestCase):
    """The parts that need no server."""

    def test_units_and_spot_check(self):
        """Every config has all phases and three repetitions, except the 0.8.5 spot check."""
        self.assertEqual(units.phases_for("omlx-lmtp"), ("prefill", "decode", "agent"))
        self.assertEqual(units.reps_for("omlx-lmtp"), (1, 2, 3))
        self.assertEqual(units.phases_for("omlx085-lmtp"), ("decode", "agent"))
        self.assertEqual(units.reps_for("omlx085-lmtp"), (1,))
        self.assertEqual(len(units.units("omlx-lmtp", "agent", 1)), 12)
        self.assertEqual(units.units("omlx-lmtp", "decode", 2, ["c4-off"])[0].key, "omlx-lmtp/decode/c4-off/r2")
        with self.assertRaises(ValueError):
            units.units("omlx-lmtp", "decode", 1, ["c3-high"])
        with self.assertRaises(ValueError):
            units.units("vllm", "decode", 1)

    def test_summarize(self):
        """Totals, prefill speed, error counts and percentiles from made-up records."""
        u = units.Unit("omlx-off", "prefill", workloads.Cell("prefill", 2, "off", size="8K"), 1)

        def rec(job, t_send, ttft, done, ok=True, prompt=8000, cached=0, out=1):
            return {
                "role": "measured", "job_id": job, "ok": ok, "error_kind": None if ok else "http",
                "error": None if ok else "HTTP 500: boom", "t_send": t_send, "t_done": done,
                "ttft_s": ttft if ok else None, "usage": {"prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": out},
            }  # fmt: skip

        rows = [rec("a", 0.0, 2.0, 2.0), rec("b", 0.0, 4.0, 4.0, cached=4000), rec("c", 0.0, None, 1.0, ok=False)]
        s = units.summarize(u, rows, 0.0, 4.0)
        self.assertEqual(s["counts"], {"measured": 3, "ok": 2, "primes": 0, "primes_ok": 0, "errors": {"http": 1}})
        self.assertEqual(s["latency"]["prefill_tps"]["median"], (4000 + 1000) / 2)  # 8000/2 and 4000/4
        self.assertEqual(s["totals"]["prefill_tps"], 12000 / 4.0)
        self.assertEqual(s["totals"]["wall_s"], 4.0)
        self.assertNotIn("error", s["requests"][2])
        units.check_no_text(s)

    def test_check_no_text(self):
        """Text keys and long strings are refused; short labels and numbers pass."""
        units.check_no_text({"a": [1, "short", {"b": None}], "error": None})
        with self.assertRaises(ValueError):
            units.check_no_text({"x": [{"content": "hello"}]})
        with self.assertRaises(ValueError):
            units.check_no_text({"x": "y" * (units.MAX_LABEL + 1)})

    def test_estimate(self):
        """Same config and cell first, then same phase and cell on any config, then the default."""
        u = units.units("omlx-lmtp", "decode", 2, ["c1-high"])[0]
        self.assertEqual(units.estimate_s(u, {}), units.ESTIMATE_S["decode"])
        self.assertEqual(units.estimate_s(u, {"mtplx-mtp/decode/c1-high/r1": 40.0}), 40.0)
        m = {"mtplx-mtp/decode/c1-high/r1": 40.0, "omlx-lmtp/decode/c1-high/r1": 10.0}
        self.assertEqual(units.estimate_s(u, m), 10.0)

    def test_estimate_from_like(self):
        """A config with no times of its own borrows those of the config it's like, before any other."""
        u = units.units("mtplx301-mtp", "agent", 1, ["hermes-c4-high"])[0]
        m = {"omlx-lmtp/agent/hermes-c4-high/r1": 60.0, "mtplx-mtp/agent/hermes-c4-high/r1": 700.0}
        self.assertEqual(units.estimate_s(u, m), 700.0)
        m["mtplx301-mtp/agent/hermes-c4-high/r1"] = 90.0
        self.assertEqual(units.estimate_s(u, m), 90.0)

    def test_status_merges(self):
        """update_status keeps earlier fields and stamps the time."""
        d = Path(tempfile.mkdtemp())
        saved, units.RUNS = units.RUNS, d
        try:
            units.update_status(a=1)
            units.update_status(b=2)
            st = json.loads(units.status_file().read_text())
            self.assertEqual((st["a"], st["b"]), (1, 2))
            self.assertLessEqual(st["updated"], time.time())
        finally:
            units.RUNS = saved
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
