import unittest
import json
from pathlib import Path
import tempfile
from qwen_bench import report


class ReportTest(unittest.TestCase):
    def test_obsidian_export_preserves_notes_and_is_idempotent(self):
        self.assertTrue(callable(getattr(report,'append_obsidian_report',None)), 'Obsidian result export missing')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); note=p/'note.md'; result=p/'report.md'; backup=p/'before.md'
            note.write_text("---\nmodified: '2026-11-22'\nstatus: research-draft\n---\n\nUser notes stay here.\n")
            result.write_text('# Qwen serving remeasurement\n\n## Results\n\nVerified numeric summary.\n')
            self.assertTrue(report.append_obsidian_report(note,result,'test-run',backup))
            self.assertFalse(report.append_obsidian_report(note,result,'test-run',backup))
            self.assertEqual(note.read_text().count('Verified numeric summary.'),1)
            self.assertIn('User notes stay here.',note.read_text())
            self.assertIn('status: research-draft',note.read_text())
            self.assertNotIn('Verified numeric summary.',backup.read_text())
    def test_report_exports_validated_numbers_without_private_payloads(self):
        self.assertTrue(callable(getattr(report,'write_report',None)), 'standalone report missing')
        from qwen_bench.workloads import digest
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); case=root/'runs/main/throughput-r0-omlx-ar-c1'; case.mkdir(parents=True)
            trial={'endpoint':{'label':'omlx-ar'},'concurrency':1,'requested_requests':16,'successful_requests':16,'valid_for_cold_comparison':True,'cache_evidence':{'observed':'cold'},'makespan_s':64.,'aggregate_tok_s':2.5,'requests':[]}
            (case/'trial.json').write_text(json.dumps(trial)); (case/'complete.json').write_text(json.dumps({'trial_sha256':digest(trial)}))
            single=case.parent/'single-hermes-r0-0-omlx-ar';single.mkdir()
            s={'endpoint':{'label':'omlx-ar'},'concurrency':1,'requests':[{'profile':'hermes','metrics':{'success':True,'ttft_visible_s':1.25,'decode_tok_s':10.5,'input_tokens':1000}}]}
            (single/'trial.json').write_text(json.dumps(s));(single/'complete.json').write_text(json.dumps({'trial_sha256':digest(s)}))
            output=report.write_report(root,'main','warm')
            text=output.read_text()
            self.assertIn('64.00',text); self.assertIn('2.50',text)
            self.assertIn('different weights',text)
            self.assertIn('1.25',text); self.assertIn('10.50',text)
            self.assertIn('PARTIAL RESULTS',text)

    def test_completion_check_tolerates_a_partially_copied_progress_line(self):
        self.assertTrue(callable(getattr(report,'timing_complete',None)), 'completion-state parser missing')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); self.assertFalse(report.timing_complete(p))
            (p/'progress.jsonl').write_text('{"event":"timing_complete"}\n{"event":')
            self.assertTrue(report.timing_complete(p))
    def test_primary_summary_excludes_unverified_failed_and_other_workloads(self):
        self.assertTrue(callable(getattr(report,'primary_trials',None)), 'report validity filter missing')
        base={'condition':'throughput-r0','validated':True,'valid_for_cold_comparison':True,'successful_requests':16,'requested_requests':16}
        trials=[base,{**base,'condition':'warmup'},{**base,'validated':False},{**base,'valid_for_cold_comparison':False},{**base,'successful_requests':15}]
        self.assertEqual(report.primary_trials(trials),[base])
