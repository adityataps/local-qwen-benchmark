import json
from pathlib import Path
import tempfile
import unittest
from qwen_bench import pipeline


class PipelineTest(unittest.TestCase):
    def test_failed_timing_stops_before_grading_and_leaves_status(self):
        self.assertTrue(callable(getattr(pipeline,'run_pipeline',None)), 'pipeline implementation missing')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'scripts').mkdir()
            (p/'scripts/run_notebook.py').write_text("import os,pathlib\ns=os.environ['BENCH_STAGE']\npathlib.Path(s+'.started').write_text('yes')\nraise SystemExit(7 if s=='main' else 0)\n")
            with self.assertRaises(RuntimeError): pipeline.run_pipeline(p,'main-test','warm-test')
            self.assertTrue((p/'main.started').exists())
            self.assertFalse((p/'judge.started').exists())
            state=json.loads((p/'pipeline-status.json').read_text())
            self.assertEqual(state['status'],'failed')
            self.assertEqual(state['stages'][0]['exit_code'],7)
