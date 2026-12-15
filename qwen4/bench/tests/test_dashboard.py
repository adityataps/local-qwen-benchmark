"""Tests for dashboard/server.py, against a temporary runs/ and results/ tree. Never reads private/.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import units  # noqa: E402
from dashboard import export, server  # noqa: E402

SECRET = "SECRET-REPLY " * 40


class DashboardTest(unittest.TestCase):
    """The API answers from a fake run, live readings come from the running unit, and no text gets out."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.saved = (units.RUNS, units.RESULTS, server.DIST, server.CACHE)
        units.RUNS, units.RESULTS = self.dir / "runs", self.dir / "results"
        server.DIST = self.dir / "dist"
        server.CACHE = server.Cache(ttl=0)
        self.queue = self.dir / "queue.txt"
        self.queue.write_text("notebooks/omlx-lmtp/decode.ipynb rep=1 cells=c1-high\n")
        unit = units.units("omlx-lmtp", "decode", 1, ["c1-high"])[0]
        self.unit = unit
        unit.dir.mkdir(parents=True)
        (unit.dir / "replies.jsonl").write_text(json.dumps({"content": SECRET}) + "\n")
        (unit.dir / "requests.jsonl").write_text(json.dumps({"error": SECRET}) + "\n")
        rows = [{"t": i, "sys_power": 50.0 + i, "gpu_temp_c": 60.0, "label": SECRET} for i in range(5)]
        (unit.dir / "machine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"t": 9, "sys_')
        (unit.dir / "process.jsonl").write_text(json.dumps({"t": 1, "server": {"footprint_bytes": 4e10}}) + "\n")
        units.update_status(
            state="running", queue=str(self.queue), current="omlx-lmtp/decode/r1", unit=unit.key, failures=[]
        )
        summary = {"unit": {"key": "x"}, "counts": {"ok": 1}, "requests": [{"job_id": "j"}], "note": SECRET}
        unit.summary_path.parent.mkdir(parents=True)
        unit.summary_path.write_text(json.dumps(summary))

    def tearDown(self):
        units.RUNS, units.RESULTS, server.DIST, server.CACHE = self.saved
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_status_live_and_queue(self):
        """Live readings are the whitelisted fields of complete lines; the queue line shows as running."""
        st = server.status()
        self.assertEqual(st["state"], "running")
        self.assertFalse(st["stale"])
        machine = st["live"]["machine"]
        self.assertEqual([m["sys_power"] for m in machine], [50.0, 51.0, 52.0, 53.0, 54.0])
        self.assertNotIn("label", machine[0])
        self.assertEqual(st["live"]["process"]["server"]["footprint_bytes"], 4e10)
        q = server.queue()
        self.assertEqual(
            [(ln["name"], ln["state"], ln["units_done"], ln["units_total"]) for ln in q["lines"]],
            [("omlx-lmtp/decode/r1", "running", 0, 1)],
        )
        (self.unit.dir / "done").touch()
        live = server.status()["live"]
        self.assertEqual(len(live["machine"]), 5)  # recent samples stay on the charts between units
        self.assertIsNone(live["unit"])
        self.assertIsNone(live["process"]["server"]["footprint_bytes"])
        self.assertEqual(server.queue()["lines"][0]["state"], "done")
        units.update_status(state="done")
        self.assertIsNone(server.status()["live"])

    def test_live_window_spans_units(self):
        """Machine samples come from every unit written lately, oldest first, cut to the last window."""
        other = units.units("omlx-lmtp", "decode", 2, ["c1-high"])[0]
        other.dir.mkdir(parents=True)
        newest = 2 + server.LIVE_WINDOW_S
        rows = [{"t": t, "sys_power": 1.0} for t in (newest - 1, newest)]
        (other.dir / "machine.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        ts = [m["t"] for m in server.status()["live"]["machine"]]
        self.assertEqual(ts, [2, 3, 4, newest - 1, newest])  # t 0 and 1 fall out of the window

    def test_stale_when_runner_quiet(self):
        """A running status with no live unit and no update for a while is flagged stale."""
        (self.unit.dir / "done").touch()
        units.update_status(updated=time.time())
        self.assertFalse(server.status()["stale"])
        raw = json.loads(units.status_file().read_text())
        raw["updated"] = time.time() - 3600
        units.status_file().write_text(json.dumps(raw))
        self.assertTrue(server.status()["stale"])

    def test_results_drop_requests_and_long_text(self):
        """Summaries come without per-request rows, and scrub drops long strings anywhere."""
        s = json.loads(json.dumps(server.scrub(server.results())))["summaries"]
        self.assertEqual(len(s), 1)
        self.assertNotIn("requests", s[0])
        self.assertNotIn("note", s[0])

    def test_static_export_has_results_only(self):
        """The public snapshot holds the scrubbed results and its meta record: no status, queue or text."""
        out = self.dir / "static"
        meta = export.export(out)
        self.assertEqual(sorted(p.name for p in (out / "api").iterdir()), ["meta.json", "results.json"])
        body = (out / "api/results.json").read_text()
        self.assertNotIn("SECRET-REPLY", body)
        s = json.loads(body)["summaries"]
        self.assertEqual(len(s), 1)
        self.assertNotIn("requests", s[0])
        self.assertEqual(meta["summaries"], 1)
        self.assertEqual(json.loads((out / "api/meta.json").read_text())["summaries"], 1)

    def test_tail_skips_cut_first_line(self):
        """Reading only the end of a file drops the partial first line."""
        f = self.dir / "t.jsonl"
        f.write_text("".join(json.dumps({"i": i, "pad": "x" * 50}) + "\n" for i in range(100)))
        rows = server.tail_jsonl(f, max_bytes=500)
        self.assertEqual(rows[-1]["i"], 99)
        self.assertEqual([r["i"] for r in rows], list(range(rows[0]["i"], 100)))

    def test_http_never_serves_text_or_files_outside_dist(self):
        """Over HTTP: no reply text in any API answer, and paths can't climb out of dist/."""
        server.DIST.mkdir()
        (server.DIST / "index.html").write_text("<html>app</html>")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            for path in ("/api/status", "/api/queue", "/api/results"):
                body = urllib.request.urlopen(base + path).read().decode()
                self.assertNotIn("SECRET-REPLY", body, path)
            for path in ("/../runs/v2/status.json", "/%2e%2e/%2e%2e/runs/v2/status.json", "/some/app/page"):
                body = urllib.request.urlopen(base + path).read().decode()
                self.assertEqual(body, "<html>app</html>", path)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
