"""Tests for bench/make_notebooks.py.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import make_notebooks, run_queue  # noqa: E402


class NotebooksTest(unittest.TestCase):
    def test_every_queued_notebook_is_written(self):
        """One notebook per config and phase (dropped configs included), with its config cell and no outputs."""
        d = Path(tempfile.mkdtemp())
        try:
            paths = make_notebooks.write_all(d)
            self.assertEqual(len(paths), 23)
            queued = {e.notebook.removeprefix("notebooks/") for e in run_queue.default_queue()}
            written = {str(p.relative_to(d)) for p in paths}
            self.assertLessEqual(queued, written)
            self.assertEqual({w.split("/")[0] for w in written - queued}, set(run_queue.DROPPED))
            nb = json.loads((d / "mtplx-dflash/agent.ipynb").read_text())
            code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertEqual(code[0], 'CONFIG = "mtplx-dflash"\nPHASE = "agent"')
            self.assertTrue(all(c.get("outputs") == [] for c in nb["cells"] if c["cell_type"] == "code"))
            self.assertIn("units.run_phase(CONFIG, PHASE, REP, CELLS, QUIET_PRODUCTION)", "\n".join(code))
            for c in code:
                compile(c, "cell", "exec")  # every cell is valid Python
            again = make_notebooks.write_all(d)
            self.assertEqual(paths, again)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
