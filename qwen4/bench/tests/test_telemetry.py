"""Tests for bench/telemetry.py. The process tests sample this test's own process, read-only.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import telemetry  # noqa: E402


def read_rows(path):
    """All rows of a JSON Lines file."""
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class Counting(telemetry.Sampler):
    """A sampler that returns its call count, and fails on the second call."""

    def __init__(self, path, interval_s):
        super().__init__(path, interval_s)
        self.calls = 0

    def sample(self):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("boom")
        return {"n": self.calls}


class SamplerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rows_on_schedule_and_errors_dont_stop_it(self):
        """Rows arrive on schedule with a time; a failing sample becomes an error row and sampling continues."""
        path = self.dir / "sub" / "x.jsonl"
        with Counting(path, 0.05) as s:
            time.sleep(0.28)
        rows = read_rows(path)
        self.assertGreaterEqual(len(rows), 4)
        self.assertEqual(s.rows, len(rows))
        self.assertEqual(rows[1]["error"], "RuntimeError: boom")
        self.assertEqual(rows[2]["n"], 3)
        self.assertTrue(all(abs(r["t"] - time.time()) < 5 for r in rows))

    def test_appends_on_resume(self):
        """A second run of the same unit adds to the file instead of replacing it."""
        path = self.dir / "x.jsonl"
        for _ in range(2):
            with Counting(path, 0.05):
                time.sleep(0.02)
        self.assertEqual(len(read_rows(path)), 2)


MACMON_SAMPLE = {
    "all_power": 41.2,
    "sys_power": 63.0,
    "gpu_power": 35.5,
    "gpu_active_ratio": 0.97,
    "temp": {"cpu_temp_avg": 51.0, "gpu_temp_avg": 63.5},
    "memory": {"ram_usage": 70_000_000_000, "swap_usage": 0, "pressure_percent": 20, "pressure_level": 0},
    "pcpu_cores": [{"active_ratio": 0.5, "core_id": 0}, {"active_ratio": 0.1, "core_id": 10}],
    "fans": [{"name": "fan0", "rpm": 1500, "max_rpm": 3625}],
    "timestamp": "2026-12-12T02:39:14+00:00",
}


class MacmonTest(unittest.TestCase):
    def test_fields(self):
        """Kept fields get flat names; anything not on the list is dropped."""
        f = telemetry.macmon_fields(MACMON_SAMPLE)
        self.assertEqual((f["gpu_power"], f["gpu_temp_c"], f["memory_pressure_pct"]), (35.5, 63.5, 20))
        self.assertEqual(f["pcpu_core_active"], [0.5, 0.1])
        self.assertEqual(f["fan_rpm"], [1500])
        self.assertIsNone(f["ane_power"])
        self.assertNotIn("timestamp", f)

    def test_reads_a_stream_and_notes_an_early_exit(self):
        """Every line becomes a row; a bad line is an error row; macmon exiting by itself is noted."""
        script = f"import json, time\nprint(json.dumps({MACMON_SAMPLE!r}), flush=True)\nprint('not json', flush=True)\n"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "macmon.jsonl"
            with telemetry.MacmonSampler(path, command=[sys.executable, "-c", script]):
                time.sleep(1.0)
            rows = read_rows(path)
        self.assertEqual(rows[0]["gpu_power"], 35.5)
        self.assertIn("JSONDecodeError", rows[1]["error"])
        self.assertIn("exited with code 0", rows[2]["error"])

    def test_stop_ends_a_running_macmon(self):
        """Stopping ends a macmon that would run forever, without logging that as an error."""
        script = f"import json, time\nwhile True:\n    print(json.dumps({MACMON_SAMPLE!r}), flush=True)\n    time.sleep(0.05)\n"
        with tempfile.TemporaryDirectory() as d:
            s = telemetry.MacmonSampler(Path(d) / "m.jsonl", command=[sys.executable, "-c", script]).start()
            time.sleep(0.5)
            s.stop()
            self.assertIsNotNone(s._proc.poll())
            self.assertGreaterEqual(s.rows, 3)
            self.assertFalse(any("error" in r for r in read_rows(Path(d) / "m.jsonl")))

    def test_missing_macmon(self):
        """A missing macmon gives one error row, no exception."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.jsonl"
            with telemetry.MacmonSampler(path, command=["/nonexistent/macmon"]):
                pass
            self.assertIn("did not start", read_rows(path)[0]["error"])


class ProcessTest(unittest.TestCase):
    def test_cpu_seconds(self):
        """ps's CPU time formats: minutes:seconds (macOS), hours first, and a day count."""
        self.assertAlmostEqual(telemetry._cpu_seconds("392:11.32"), 392 * 60 + 11.32)
        self.assertAlmostEqual(telemetry._cpu_seconds("1:02:03.45"), 3723.45)
        self.assertAlmostEqual(telemetry._cpu_seconds("2-01:02:03"), 2 * 86400 + 3723)

    def test_tree(self):
        """A root's descendants at every depth, and nothing for a missing root."""
        table = {1: (0, 0), 10: (1, 0), 11: (10, 0), 12: (10, 0), 20: (1, 0), 30: (2, 0)}
        self.assertEqual(sorted(telemetry._tree(table, 10)), [10, 11, 12])
        self.assertEqual(telemetry._tree(table, 99), [])

    def test_nested_roots_split(self):
        """A named root inside another name's tree counts only under its own name, with its descendants."""
        table = {1: (0, 0), 10: (1, 0), 11: (10, 0), 12: (10, 0), 20: (1, 0)}
        trees = telemetry._split_trees(table, {"client": 1, "server": 10})
        self.assertEqual((sorted(trees["client"]), sorted(trees["server"])), ([1, 20], [10, 11, 12]))
        self.assertEqual(telemetry._split_trees(table, {"a": 10, "b": 10}), {"a": [10, 12, 11], "b": [10, 12, 11]})

    def test_parse_footprint(self):
        """One footprint per process header line; the TOTAL and shared lines are ignored."""
        text = (
            "Python [7991]: 64-bit    Footprint: 23236143160 B (16384 bytes per page)\n"
            "23236094008 B    79691776 B      491520 B       3615    TOTAL\n"
            "Shared with zsh [71441]:\n"
            "    49152 B           0 B           0 B          3    TOTAL\n"
            "ollama runner [5]: 64-bit    Footprint: 2654640 B (16384 bytes per page)\n"
        )
        self.assertEqual(telemetry._parse_footprint(text), {7991: 23236143160, 5: 2654640})

    @unittest.skipUnless(shutil.which("footprint"), "needs macOS's footprint tool")
    def test_samples_a_real_process_tree(self):
        """This process, with a child: both counted, a real footprint, CPU use from the second row on."""
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
        try:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "process.jsonl"
                with telemetry.ProcessSampler(path, {"me": os.getpid(), "gone": 999_999_999}, 0.2):
                    sum(i * i for i in range(2_000_000))  # some CPU work
                    time.sleep(0.3)
                rows = read_rows(path)
        finally:
            child.kill()
            child.wait()
        self.assertGreaterEqual(len(rows), 2)
        first, second = rows[0], rows[1]
        self.assertGreaterEqual(first["me"]["pids"], 2)
        self.assertGreater(first["me"]["footprint_bytes"], 1_000_000)
        self.assertIsNone(first["me"]["cpu_cores"])
        self.assertGreaterEqual(second["me"]["cpu_cores"], 0.0)
        self.assertEqual(first["gone"], {"pids": 0})


SECRET = "the user asked about their bank password"
MTPLX_SNAPSHOT = {
    "active_requests": 2,
    "memory_pressure_level": 1,
    "profile": {"summary": "Sustained Mode plus verify kernels"},
    "in_flight": [{"request_id": "chatcmpl-a", "prompt_preview": SECRET}],
    "mem": {"ok": True, "phys_footprint_bytes": 31_923_934_832, "note": "x"},
    "scheduler": {
        "mode": "serial",
        "v3_scheduler": {
            "waiting": 0,
            "active": 2,
            "stats": {"mean_batch_size": 3.98, "aggregate_decode_tok_s": 138.2, "batch_histogram": {"4": 9}},
            "active_slots": [
                {"request_id": "chatcmpl-a", "phase": "decoding", "verify_width": 3, "tokens_generated": 292}
            ],
        },
    },
    "recent": [
        {
            "request_id": "chatcmpl-b",
            "completed_at_s": 100.0,
            "completion_tokens": 300,
            "verify_calls": 172,
            "accepted_drafts": 128,
            "accepted_by_depth": [90, 38],
            "finish_reason": "length",
            "request_last_user_preview": SECRET,
        }
    ],
}


class Status(http.server.BaseHTTPRequestHandler):
    """Serves MTPLX_SNAPSHOT at /v1/mtplx/snapshot and 500 elsewhere."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path != "/v1/mtplx/snapshot":
            self.send_response(500)
            self.end_headers()
            return
        body = json.dumps(MTPLX_SNAPSHOT).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class StatusTest(unittest.TestCase):
    def test_mtplx_fields_and_no_text(self):
        """The kept numbers come through, each finished request once, and no prompt text at all."""
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Status)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "status.jsonl"
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                with telemetry.StatusPoller(path, base + "/v1/mtplx/snapshot", telemetry.MtplxFields(), 0.05):
                    time.sleep(0.2)
                text = path.read_text()
                rows = read_rows(path)
                with telemetry.StatusPoller(path, base + "/other", telemetry.omlx_fields, 0.05):
                    time.sleep(0.07)
                bad = read_rows(path)[len(rows)]
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertNotIn(SECRET, text)
        self.assertNotIn("Sustained", text)
        r = rows[0]
        self.assertEqual(r["scheduler"]["stats"], {"mean_batch_size": 3.98, "aggregate_decode_tok_s": 138.2})
        self.assertEqual(r["scheduler"]["mode"], "serial")
        self.assertEqual(r["slots"][0]["verify_width"], 3)
        self.assertEqual(r["mem"], {"ok": True, "phys_footprint_bytes": 31_923_934_832})
        self.assertEqual(r["finished"][0]["accepted_by_depth"], [90, 38])
        self.assertEqual(r["finished"][0]["verify_calls"], 172)
        self.assertTrue(all(row["finished"] == [] for row in rows[1:]))  # reported once
        self.assertIn("HTTP Error 500", bad["error"])

    def test_omlx_and_ollama_fields(self):
        """oMLX keeps only numbers; Ollama keeps each model's name, sizes and context length."""
        self.assertEqual(
            telemetry.omlx_fields(
                {"status": "ok", "active_requests": 3, "loaded_models": ["m"], "uptime_seconds": 5.0}
            ),
            {"active_requests": 3, "uptime_seconds": 5.0},
        )
        ps = {"models": [{"name": "qwen4:35b-a3b", "size": 9, "size_vram": 8, "context_length": 131072, "digest": "x"}]}
        self.assertEqual(
            telemetry.ollama_fields(ps),
            {"models": [{"name": "qwen4:35b-a3b", "size": 9, "size_vram": 8, "context_length": 131072}]},
        )

    def test_for_runtime(self):
        """Each runtime gets its own endpoint, and Ollama a slower interval."""
        p = telemetry.StatusPoller.for_runtime("ollama", "http://h:1/", "x.jsonl")
        self.assertEqual((p.url, p.interval_s), ("http://h:1/api/ps", 5.0))
        self.assertTrue(
            telemetry.StatusPoller.for_runtime("mtplx", "http://h:1", "x").url.endswith("/v1/mtplx/snapshot")
        )
        with self.assertRaises(ValueError):
            telemetry.StatusPoller.for_runtime("vllm", "http://h:1", "x")


def local(ts):
    """A local "YYYY-MM-DD HH:MM:SS" time as time.time() seconds."""
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()


OMLX_LOG = """2026-12-11 09:44:30,000 - omlx.scheduler - INFO - startup line before the window
2026-12-11 09:44:35,544 - omlx.patches.mlx_lm_mtp.batch_generator - INFO - MTP[0] finish=stop tokens=5 cycles=2 tok/cycle=2.50 accept=1/3 (33.3%) depth[d1=1/2,d2=0/1,d3=0/0] emits[init=2,draft=1,bonus=0,verify=2] timing[backbone=126.8ms mtp=5.4ms sample=0.1ms cache=0.9ms]
2026-12-11 09:44:40,878 - omlx.patches.mlx_lm_mtp.batch_generator - INFO - MTP[1] finish=length tokens=8 cycles=4 tok/cycle=2.00 accept=2/6 (33.3%) emits[init=2,draft=2,bonus=0,verify=4] timing[backbone=73.3ms mtp=5.9ms sample=0.1ms cache=1.6ms]
2026-12-11 09:44:41,000 - omlx.patches.mlx_lm_mtp.batch_generator - INFO - Lightning MTP batch parked: rows=4 standard_ms=12.000 cooldown=8
2026-12-11 09:44:41,500 - omlx.patches.mlx_vlm_mtp.qwen35_vlm_model - INFO - Patched mlx_vlm.models.qwen3_5.Model.sanitize for MTP
2026-12-11 09:44:42,000 - omlx.scheduler - INFO - vlm_mtp stats: request=abc finish=length rounds=10 accepted=20/30 (66.7%) tokens_per_round=3.00 emitted=30 block_size=4
2026-12-11 09:44:43,000 - omlx.scheduler - INFO - vlm_mtp routing skipped for def: drafter is busy with 1 request(s); falling back to BatchGenerator
2026-12-11 09:44:43,500 - omlx.scheduler - INFO - vlm_mtp routing skipped for ghi: scheduler contention (running=1 waiting=0 prefilling=0); falling back to BatchGenerator
    a continuation line without a time
2026-12-11 09:50:00,000 - omlx.patches.mlx_lm_mtp.batch_generator - INFO - MTP[9] finish=stop tokens=99 cycles=9 tok/cycle=11.00 accept=9/9 (100%) after the window
"""

OLLAMA_LOG = """time=2026-12-11T19:43:48.909-05:00 level=INFO source=scheduler.go:239 msg="MLX request scheduler" parallel=4
time=2026-12-11T19:43:53.707-05:00 level=INFO source=speculate_stats.go:62 msg="speculative decode stats" iterations=176 drafted=194 accepted=124 acceptance=0.64 avg_draft=1.10
time=2026-12-11T19:43:57.927-05:00 level=INFO source=speculate_stats.go:62 msg="speculative decode stats" iterations=180 drafted=180 accepted=120 acceptance=0.67 avg_draft=1.00
time=2026-12-11T19:59:00.000-05:00 level=INFO source=speculate_stats.go:62 msg="speculative decode stats" iterations=1 drafted=1 accepted=1
"""


class SpecStatsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_omlx(self):
        """MTP lines (Lightning MTP or DFlash), batch events and stray vlm_mtp lines, only inside the window."""
        log = self.dir / "server.log"
        log.write_text(OMLX_LOG)
        st = telemetry.spec_stats("omlx", local("2026-12-11 09:44:35"), local("2026-12-11 09:44:44"), log=log)
        o = st["omlx"]
        self.assertEqual((o["requests"], o["tokens"], o["steps"], o["tokens_per_step"]), (2, 13, 6, 13 / 6))
        self.assertAlmostEqual(o["accept_rate"], 3 / 9)
        self.assertEqual((st["batch_parked"], st["batch_activated"], st["vlm_mtp_lines"]), (1, 0, 3))

    def test_log_offset(self):
        """Reading from an offset skips everything before it."""
        log = self.dir / "server.log"
        log.write_text(OMLX_LOG)
        offset = OMLX_LOG.index("2026-12-11 09:44:40")
        st = telemetry.spec_stats("omlx", 0, 2e9, log=log, log_offset=offset)
        self.assertEqual(st["omlx"]["requests"], 2)  # MTP[1] and MTP[9]; MTP[0] is before the offset

    def test_ollama(self):
        """tokens = iterations + accepted; the line after the window is left out."""
        log = self.dir / "ollama.log"
        log.write_text(OLLAMA_LOG)
        t0 = datetime.fromisoformat("2026-12-11T19:43:50-05:00").timestamp()
        st = telemetry.spec_stats("ollama", t0, t0 + 10, log=log)["ollama"]
        self.assertEqual((st["requests"], st["tokens"], st["steps"]), (2, 600, 356))
        self.assertAlmostEqual(st["tokens_per_step"], 600 / 356)
        self.assertAlmostEqual(st["accept_rate"], 244 / 374)

    def test_mtplx(self):
        """Finished-request records in the window; drafted unknown unless MTPLX reports drafts or rejections."""
        rows = [
            {
                "t": 1,
                "finished": [
                    {"completed_at_s": 100.0, "completion_tokens": 300, "verify_calls": 172, "accepted_drafts": 128}
                ],
            },
            {"t": 2, "finished": [{"completed_at_s": 500.0, "completion_tokens": 9, "verify_calls": 9}]},
            {"t": 3, "error": "URLError"},
        ]
        with_rejections = [
            {
                "finished": [
                    {
                        "completed_at_s": 100.0,
                        "completion_tokens": 10,
                        "verify_calls": 6,
                        "accepted_drafts": 4,
                        "rejected_drafts": 4,
                    }
                ]
            }
        ]
        self.assertEqual(telemetry.spec_stats("mtplx", 90, 110, status=with_rejections)["mtplx"]["accept_rate"], 0.5)
        st = telemetry.spec_stats("mtplx", 90, 110, status=rows)["mtplx"]
        self.assertEqual((st["requests"], st["tokens"], st["steps"], st["accepted"]), (1, 300, 172, 128))
        self.assertAlmostEqual(st["tokens_per_step"], 300 / 172)
        self.assertIsNone(st["drafted"])
        self.assertIsNone(st["accept_rate"])

    def test_nothing_in_the_window(self):
        """No log, or nothing in the window: zero counts and None ratios, no error."""
        st = telemetry.spec_stats("ollama", 0, 1, log=self.dir / "missing.log")["ollama"]
        self.assertEqual((st["requests"], st["tokens_per_step"], st["accept_rate"]), (0, None, None))


class SummaryTest(unittest.TestCase):
    def test_machine(self):
        """Means, peaks and energy over the window only; error rows and unread temperatures are skipped."""
        rows = [
            {"t": 0, "sys_power": 999.0},  # before the window
            {
                "t": 10,
                "sys_power": 60.0,
                "all_power": 40.0,
                "gpu_power": 30.0,
                "gpu_temp_c": None,
                "cpu_temp_c": 50.0,
                "fan_rpm": [1000, 1200],
                "gpu_active_ratio": 0.9,
            },
            {"t": 11, "error": "macmon exited"},
            {
                "t": 12,
                "sys_power": 80.0,
                "all_power": 60.0,
                "gpu_power": 50.0,
                "gpu_temp_c": 70.0,
                "cpu_temp_c": 55.0,
                "fan_rpm": [1500, 1400],
                "gpu_active_ratio": 1.0,
            },
        ]
        m = telemetry.summarize_machine(rows, 10, 14)
        self.assertEqual(m["samples"], 2)
        self.assertEqual((m["sys_w_mean"], m["sys_w_max"], m["sys_energy_j"]), (70.0, 80.0, 280.0))
        self.assertEqual((m["gpu_temp_c_max"], m["cpu_temp_c_max"], m["fan_rpm_max"]), (70.0, 55.0, 1500))
        self.assertAlmostEqual(m["gpu_active_mean"], 0.95)
        self.assertIsNone(m["ram_w_mean"])

    def test_process(self):
        """Peak footprint and CPU per name; a name that was never running gets None."""
        rows = [
            {"t": 1, "server": {"pids": 2, "footprint_bytes": 10, "cpu_cores": None}, "dash": {"pids": 0}},
            {"t": 2, "server": {"pids": 2, "footprint_bytes": 30, "cpu_cores": 1.0}, "dash": {"pids": 0}},
            {"t": 3, "server": {"pids": 2, "footprint_bytes": 20, "cpu_cores": 3.0}, "dash": {"pids": 0}},
        ]
        p = telemetry.summarize_process(rows, 0, 10)
        self.assertEqual(p["server"], {"footprint_bytes_max": 30, "cpu_cores_mean": 2.0, "cpu_cores_max": 3.0})
        self.assertEqual(p["dash"], {"footprint_bytes_max": None, "cpu_cores_mean": None, "cpu_cores_max": None})

    def test_read_jsonl_skips_a_cut_line(self):
        """A last line cut short by a crash is skipped; a missing file is empty."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.jsonl"
            path.write_text('{"t": 1}\n{"t": 2}\n{"t": 3, "sys_po')
            self.assertEqual(telemetry.read_jsonl(path), [{"t": 1}, {"t": 2}])
            self.assertEqual(telemetry.read_jsonl(Path(d) / "missing.jsonl"), [])


class DiskTest(unittest.TestCase):
    def test_dir_bytes(self):
        """Allocated size of a folder tree; None for a folder that doesn't exist."""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a").mkdir()
            (Path(d) / "a" / "f").write_bytes(b"x" * 100_000)
            self.assertGreaterEqual(telemetry.dir_bytes(d), 100_000)
            self.assertIsNone(telemetry.dir_bytes(Path(d) / "missing"))


if __name__ == "__main__":
    unittest.main()
