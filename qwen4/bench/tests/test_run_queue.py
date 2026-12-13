"""Tests for bench/run_queue.py. A fake runner stands in for nbconvert; nothing starts a server.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import run_queue, units  # noqa: E402


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.saved = (units.RUNS, units.RESULTS)
        units.RUNS, units.RESULTS = self.dir / "runs", self.dir / "results"

    def tearDown(self):
        units.RUNS, units.RESULTS = self.saved
        shutil.rmtree(self.dir, ignore_errors=True)

    def finish(self, entry, n=None):
        """Mark ``n`` of the entry's units (all by default) done, as a finished notebook would."""
        for u in entry.units()[:n]:
            u.dir.mkdir(parents=True, exist_ok=True)
            (u.dir / "done").write_text("x")

    def test_parse(self):
        """Lines, comments and options; bad lines name their line number."""
        q = run_queue.parse(
            "# header\n\nnotebooks/omlx-lmtp/decode.ipynb rep=1\n"
            "notebooks/mtplx-mtp/agent.ipynb rep=0 cells=openclaw-c2-off,hermes-c1-high  # smoke\n"
        )
        self.assertEqual([e.name for e in q], ["omlx-lmtp/decode/r1", "mtplx-mtp/agent/r0"])
        self.assertEqual(q[1].cells, ("openclaw-c2-off", "hermes-c1-high"))
        self.assertEqual(run_queue.parse(q[1].line())[0], q[1])
        for bad, msg in (
            ("notebooks/omlx-lmtp/decode.ipynb", "line 1: missing rep"),
            ("notebooks/omlx-lmtp/decode.ipynb rep=1 x=2", "unknown option"),
            ("notebooks/omlx-lmtp/report.ipynb rep=1", "must be a phase"),
            ("notebooks/vllm/decode.ipynb rep=1", "unknown config"),
            ("notebooks/omlx-lmtp/decode.ipynb rep=1 cells=c9-high", "no cells"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                run_queue.parse(bad)

    def test_default_queue_order(self):
        """Repetition-major; each config's phases together; the spot check once, at the end of rep 1; dropped
        configs left out."""
        q = run_queue.default_queue()
        self.assertEqual(len(q), 11 * 3 * 3 + 2)
        self.assertNotIn("mtplx-off", {e.config for e in q})
        self.assertEqual([e.rep for e in q], sorted(e.rep for e in q))
        self.assertEqual([e.name for e in q[:3]], ["omlx-off/prefill/r1", "omlx-off/decode/r1", "omlx-off/agent/r1"])
        spot = [e.name for e in q if e.config == "omlx085-lmtp"]
        self.assertEqual(spot, ["omlx085-lmtp/decode/r1", "omlx085-lmtp/agent/r1"])
        self.assertEqual(q[19].name, "omlx085-lmtp/agent/r1")
        self.assertEqual(q[20].name, "ollama-dflash/prefill/r1")  # the 2026-12-13 configs follow, in each rep
        self.assertEqual(q[-1].name, "mtplx301-dflash/agent/r3")
        f = self.dir / "queue.txt"
        run_queue.write_queue(f)
        self.assertEqual(run_queue.parse(f.read_text()), q)
        self.assertIn("# Left out: mtplx-off, dropped 2026-12-12", f.read_text())

    def test_ollama_manifest(self):
        """A library tag maps to its manifest in Ollama's store; no tag means latest."""
        lib = run_queue.servers.OLLAMA_STORE / "manifests/registry.ollama.ai/library"
        self.assertEqual(run_queue.ollama_manifest("qwen4:35b-a3b-dflash2-nvfp4"), lib / "qwen4/35b-a3b-dflash2-nvfp4")
        self.assertEqual(run_queue.ollama_manifest("qwen4"), lib / "qwen4/latest")

    def test_estimate_and_dry_run(self):
        """Unfinished units plus a server start per unfinished line; the dry run prints totals and runs nothing."""
        q = run_queue.parse("notebooks/omlx-lmtp/decode.ipynb rep=1\nnotebooks/omlx-lmtp/agent.ipynb rep=1\n")
        full = run_queue.remaining_s(q, {})
        self.assertEqual(full, 2 * units.SERVER_START_S + 6 * 30.0 + 12 * 240.0)
        self.finish(q[0])
        self.assertEqual(run_queue.remaining_s(q, {}), units.SERVER_START_S + 12 * 240.0)
        out = io.StringIO()
        run_queue.dry_run(q, out=out)
        text = out.getvalue()
        self.assertIn("6/6  done", text)
        self.assertIn("6/18 units done", text)
        self.assertFalse(units.status_file().exists())  # ran nothing

    def test_run_skips_done_and_stops(self):
        """Done lines are skipped; a runner that finishes its units counts as ran; STOP ends the queue."""
        q = run_queue.parse(
            "notebooks/omlx-lmtp/decode.ipynb rep=1\nnotebooks/omlx-off/decode.ipynb rep=1\nnotebooks/mtplx-mtp/decode.ipynb rep=1\n"
        )
        self.finish(q[0])
        seen = []

        def runner(e, allow):
            seen.append((e.name, allow))
            self.finish(e)
            units.stop_file().touch()  # someone asks to stop while this notebook runs
            return 0

        r = run_queue.run(q, runner=runner)
        self.assertEqual(seen, [("omlx-off/decode/r1", False)])
        self.assertEqual(
            (r["skipped"], r["ran"], r["stopped"]), (["omlx-lmtp/decode/r1"], ["omlx-off/decode/r1"], True)
        )
        st = json.loads(units.status_file().read_text())
        self.assertEqual((st["state"], st["units_done"], st["units_total"], st["lines_done"]), ("stopped", 12, 18, 2))

    def test_failures(self):
        """A failed line is recorded and the queue moves on; two failures in a row end it."""
        q = run_queue.parse(
            "".join(f"notebooks/{c}/decode.ipynb rep=1\n" for c in ("omlx-off", "omlx-lmtp", "mtplx-off", "mtplx-mtp"))
        )
        codes = iter([1, 0, 1, 1])

        def runner(e, allow):
            code = next(codes)
            if code == 0:
                self.finish(e)
            return code

        r = run_queue.run(q, runner=runner)
        self.assertEqual(r["ran"], ["omlx-lmtp/decode/r1"])
        self.assertEqual(
            [f["line"] for f in r["failed"]], ["omlx-off/decode/r1", "mtplx-off/decode/r1", "mtplx-mtp/decode/r1"]
        )
        self.assertEqual(json.loads(units.status_file().read_text())["state"], "failed")

    def test_partial_line_is_a_failure(self):
        """A notebook that exits 0 without finishing its units (and no STOP) counts as failed."""
        q = run_queue.parse("notebooks/omlx-off/decode.ipynb rep=1\n")

        def runner(e, allow):
            self.finish(e, 2)
            return 0

        self.assertEqual(len(run_queue.run(q, runner=runner)["failed"]), 1)


if __name__ == "__main__":
    unittest.main()
