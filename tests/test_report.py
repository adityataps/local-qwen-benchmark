import unittest
import json
from pathlib import Path
import tempfile
from qwen_bench import report


class ReportTest(unittest.TestCase):
    def test_report_exports_validated_numbers_without_private_payloads(self):
        self.assertTrue(callable(getattr(report,'write_report',None)), 'standalone report missing')
        from qwen_bench.workloads import digest
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); case=root/'runs/main/throughput-r0-omlx-ar-c1'; case.mkdir(parents=True)
            trial={'endpoint':{'label':'omlx-ar'},'concurrency':1,'requested_requests':16,'successful_requests':16,'valid_for_cold_comparison':True,'cache_evidence':{'observed':'cold'},'makespan_s':64.,'aggregate_tok_s':2.5,'requests':[]}
            (case/'trial.json').write_text(json.dumps(trial)); (case/'complete.json').write_text(json.dumps({'trial_sha256':digest(trial)}))
            output=report.write_report(root,'main','warm')
            text=output.read_text()
            self.assertIn('64.00',text); self.assertIn('2.50',text)
            self.assertIn('different weights',text)
    def test_primary_summary_excludes_unverified_failed_and_other_workloads(self):
        self.assertTrue(callable(getattr(report,'primary_trials',None)), 'report validity filter missing')
        base={'condition':'throughput-r0','validated':True,'valid_for_cold_comparison':True,'successful_requests':16,'requested_requests':16}
        trials=[base,{**base,'condition':'warmup'},{**base,'validated':False},{**base,'valid_for_cold_comparison':False},{**base,'successful_requests':15}]
        self.assertEqual(report.primary_trials(trials),[base])
