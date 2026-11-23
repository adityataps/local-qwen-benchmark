import json
from pathlib import Path
import tempfile
import unittest


class ValidationGateTest(unittest.TestCase):
    def fixture(self, root, status='running'):
        (root/'pipeline-status.json').write_text(json.dumps({'status':status,'main_run_id':'main','warm_run_id':'warm'}))
        for name in ['main','warm']:
            run=root/'runs'/name; run.mkdir(parents=True)
            (run/'progress.jsonl').write_text('{"event":"timing_complete"}\n')
            (run/'restore-1.json').write_text(json.dumps({'restored':True,'restore_errors':[],'config_hashes_changed':[]}))

    def test_running_job_waits_and_complete_restored_job_is_ready(self):
        from qwen_bench.mtp_validation import prior_ready
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.fixture(root)
            self.assertFalse(prior_ready(root,'main','warm'))
            (root/'pipeline-status.json').write_text(json.dumps({'status':'complete','main_run_id':'main','warm_run_id':'warm'}))
            self.assertTrue(prior_ready(root,'main','warm'))

    def test_changed_run_incomplete_timing_and_unrestored_receipt_never_start(self):
        from qwen_bench.mtp_validation import prior_ready
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.fixture(root,'failed')
            with self.assertRaises(RuntimeError): prior_ready(root,'other','warm')
            (root/'runs/warm/progress.jsonl').write_text('')
            with self.assertRaises(RuntimeError): prior_ready(root,'main','warm')
            (root/'runs/warm/progress.jsonl').write_text('{"event":"timing_complete"}\n')
            (root/'runs/warm/restore-1.json').write_text('{"restored":false}')
            with self.assertRaises(RuntimeError): prior_ready(root,'main','warm')

    def test_failed_judging_after_restored_timing_does_not_require_repeating_timing(self):
        from qwen_bench.mtp_validation import prior_ready
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.fixture(root,'failed')
            self.assertTrue(prior_ready(root,'main','warm'))
