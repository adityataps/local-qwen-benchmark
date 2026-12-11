import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class ValidationGateTest(unittest.TestCase):
    def test_full_matrix_acceptance_proof_rejects_stale_view_and_failed_checks(self):
        from qwen_bench import mtp_validation
        self.assertTrue(callable(getattr(mtp_validation,'verify_norm_diagnostic',None)))
        from qwen_bench.workloads import digest
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); approval={'overlay':'fixed-runtime','model_view':'fixed-view'}
            (root/'overlay-approval.json').write_text(json.dumps(approval))
            receipt=root/'restore-1.json';receipt.write_text(json.dumps({'restored':True,'restore_errors':[],'config_hashes_changed':[]}))
            conditions=[]
            for mode in ['ar','mtp']:
                for c in [1,2,4]:
                    conditions.append({'mode':mode,'concurrency':c,'successful':8,'requested':8,'objective_passed':6,'objective_total':6,'drafted':6 if mode=='mtp' else 0,'accepted':3 if mode=='mtp' else 0,'draft_emits':3 if mode=='mtp' else 0})
                    case=root/f'{mode}-c{c}';case.mkdir();trial={'successful_requests':8,'requested_requests':8}
                    (case/'trial.json').write_text(json.dumps(trial));(case/'complete.json').write_text(json.dumps({'trial_sha256':digest(trial)}))
            summary={'restoration_verified':True,'restoration_receipt':str(receipt),'conditions':conditions}
            path=root/'summary.json';path.write_text(json.dumps(summary))
            proof=mtp_validation.verify_norm_diagnostic(root,approval)
            self.assertEqual(proof['run_id'],root.name)
            with self.assertRaises(RuntimeError):mtp_validation.verify_norm_diagnostic(root,{**approval,'model_view':'other'})
            summary['conditions'][3]['accepted']=0;path.write_text(json.dumps(summary))
            with self.assertRaises(RuntimeError):mtp_validation.verify_norm_diagnostic(root,approval)
            summary['conditions'][3]['accepted']=3;path.write_text(json.dumps(summary))
            receipt.write_text(json.dumps({'restored':True,'restore_errors':[],'config_hashes_changed':['changed']}))
            with self.assertRaises(RuntimeError):mtp_validation.verify_norm_diagnostic(root,approval)

    def test_diagnostic_debug_is_scoped_even_on_failure(self):
        from qwen_bench import mtp_validation
        self.assertTrue(callable(getattr(mtp_validation,'diagnostic_logging',None)))
        with patch.dict(os.environ,{'BENCH_OMLX_LOG_LEVEL':'info'}):
            with self.assertRaises(RuntimeError):
                with mtp_validation.diagnostic_logging():
                    self.assertEqual(os.environ['BENCH_OMLX_LOG_LEVEL'],'debug')
                    raise RuntimeError('diagnostic failed')
            self.assertEqual(os.environ['BENCH_OMLX_LOG_LEVEL'],'info')

    def test_acceleration_gate_requires_accepted_and_emitted_drafts(self):
        from qwen_bench.mtp_validation import validate_condition
        row={'mode':'mtp','concurrency':1,'objective_passed':6,'objective_total':6,
             'drafted':10,'accepted':0,'draft_emits':0,'require_positive_acceptance':True}
        with self.assertRaises(RuntimeError): validate_condition(row)
        with self.assertRaises(RuntimeError): validate_condition({**row,'accepted':3})
        validate_condition({**row,'accepted':3,'draft_emits':3})

    def test_segment_evidence_retains_handoffs_and_multirow_cost_observations(self):
        from qwen_bench.mtp_validation import mtp_log_evidence
        log='''MTP[7] finish=late-join-handoff tokens=10 cycles=4 accept=3/7 emits[init=2,draft=3,bonus=2,verify=3]
Lightning MTP batch activated for 2 sequences
Lightning MTP batch cost: rows=2 depth=1 accepts=[1, 0] ms=20.000 next_depth=1
MTP[7] finish=batch-parked tokens=8 cycles=3 accept=2/5 emits[init=2,draft=2,bonus=1,verify=3]
Lightning MTP batch parked: rows=2 standard_ms=21.000 cooldown=256'''
        evidence=mtp_log_evidence(log)
        self.assertEqual(len(evidence['segments']),2)
        self.assertEqual([r['accepted'] for r in evidence['segments']],[3,2])
        self.assertEqual(evidence['multirow_verify_observations'][0]['accepted_by_row'],[1,0])
        self.assertTrue(evidence['multirow_acceptance_observed'])
        self.assertFalse(mtp_log_evidence('Lightning MTP batch activated for 2 sequences')['multirow_acceptance_observed'])

    def fixture(self, root, status='running'):
        state={'status':status,'main_run_id':'main','warm_run_id':'warm','stages':[]}
        for name in ['main','warm']:
            run=root/'runs'/name; run.mkdir(parents=True)
            start='2026-11-23T01:00:00+00:00'; end='2026-11-23T02:00:00+00:00'
            state['stages'].append({'stage':name,'run_id':name,'status':'complete','exit_code':0,'started_utc':start,'finished_utc':end})
            events=[{'event':'experiment_start','stage':name,'receipt':str(run/'restore-1.json'),'utc':start},{'event':'timing_complete','utc':end},{'event':'services_restored','utc':end}]
            (run/'progress.jsonl').write_text('\n'.join(json.dumps(e) for e in events)+'\n')
            (run/'restore-1.json').write_text(json.dumps({'restored':True,'restore_errors':[],'config_hashes_changed':[]}))
        (root/'pipeline-status.json').write_text(json.dumps(state))

    def test_running_job_waits_and_complete_restored_job_is_ready(self):
        from qwen_bench.mtp_validation import prior_ready
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.fixture(root)
            self.assertFalse(prior_ready(root,'main','warm'))
            state=json.loads((root/'pipeline-status.json').read_text()); state['status']='complete'
            (root/'pipeline-status.json').write_text(json.dumps(state))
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

    def test_historic_markers_and_truthy_or_missing_receipt_fields_do_not_qualify(self):
        from qwen_bench.mtp_validation import prior_ready
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.fixture(root,'failed')
            state=json.loads((root/'pipeline-status.json').read_text()); state['stages'][0]['status']='failed'
            (root/'pipeline-status.json').write_text(json.dumps(state))
            with self.assertRaises(RuntimeError): prior_ready(root,'main','warm')
            state['stages'][0]['status']='complete'; (root/'pipeline-status.json').write_text(json.dumps(state))
            receipt=root/'runs/main/restore-1.json'
            for value in [{'restored':'false','restore_errors':[],'config_hashes_changed':[]},{'restored':True}]:
                receipt.write_text(json.dumps(value))
                with self.assertRaises(RuntimeError): prior_ready(root,'main','warm')

    def test_validation_slot_holds_the_original_pipeline_lock(self):
        from qwen_bench.mtp_validation import prior_slot
        from qwen_bench.host import exclusive_lock
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.fixture(root,'complete')
            with prior_slot(root,'main','warm'):
                with self.assertRaises(RuntimeError):
                    with exclusive_lock(root/'pipeline.lock'): pass

    def test_ar_drafting_is_rejected_and_c2_without_counters_is_inconclusive(self):
        from qwen_bench.mtp_validation import validate_condition
        row={'mode':'ar','concurrency':1,'objective_passed':6,'objective_total':6,'drafted':1}
        with self.assertRaises(RuntimeError): validate_condition(row)
        validate_condition({**row,'mode':'mtp','concurrency':2,'drafted':0})

    def test_failed_preflight_report_does_not_claim_both_modes_ran(self):
        from qwen_bench.mtp_validation import write_report
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); write_report(root,{'status':'failed','error':'view changed'},{'conditions':[]})
            text=(root/'VALIDATION_REPORT.md').read_text()
            self.assertNotIn('AR and MTP use the same repaired view',text)
            self.assertIn('No completed measured conditions',text)

    def test_view_is_checked_against_independent_approval_and_complete_inventory(self):
        from qwen_bench.mtp_validation import verify_view
        from qwen_bench.mtp_repair import create_view
        from qwen_bench.host import MODEL
        from test_mtp_repair import RepairTest
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source,proposal=RepairTest().fixture(root); view=root/MODEL
            approval=create_view(source,view,proposal)
            verify_view(view,approval)
            (view/'extra.safetensors').write_text('unexpected')
            with self.assertRaises(RuntimeError): verify_view(view,approval)
            (view/'extra.safetensors').unlink()
            changed=json.loads(json.dumps(approval)); changed['linked_files'].pop('tokenizer.json')
            (view/'repair-manifest.json').write_text(json.dumps(changed))
            with self.assertRaises(RuntimeError): verify_view(view,approval)

    def test_cleanup_result_is_recorded_independently_of_validation_failure(self):
        from qwen_bench.mtp_validation import record_restoration,write_report
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); receipt=root/'restore.json'
            receipt.write_text('{"restored":true,"restore_errors":[],"config_hashes_changed":[]}')
            summary={'conditions':[],'restoration_verified':False}
            try:
                raise ValueError('answer check failed')
            except ValueError:
                pass
            finally:
                record_restoration(receipt,summary)
            self.assertIs(summary['restoration_verified'],True)
            write_report(root,{'status':'failed','error':'answer check failed'},summary)
            self.assertIn('Restoration verified: True',(root/'VALIDATION_REPORT.md').read_text())
