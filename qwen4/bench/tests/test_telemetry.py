"""Tests for bench/telemetry.py. The process tests sample this test's own process, read-only.

python3 -m unittest discover -s bench/tests      (from qwen4/)
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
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
