import copy
import asyncio
import unittest
import tempfile
from pathlib import Path
import json
import os
from unittest.mock import patch
from qwen_bench import experiment


class ExperimentTest(unittest.TestCase):
    def test_primary_timing_rejects_debug_before_service_or_model_access(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'BENCH_OMLX_LOG_LEVEL':'debug'}):
            with self.assertRaisesRegex(ValueError,'INFO'):
                asyncio.run(experiment.run_experiment(Path(d),'main','never-start',['omlx-ar-native']))
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_engine_selection_rejects_unknown_empty_and_duplicate_backends(self):
        self.assertTrue(callable(getattr(experiment,'resolve_engines',None)), 'targeted notebook engine selection missing')
        for selected in [[],['typo'],['omlx-ar','omlx-ar']]:
            with self.assertRaises(ValueError): experiment.resolve_engines(selected)
        with patch.dict(os.environ,{'BENCH_ENGINES':'omlx-ar'}):
            self.assertEqual(experiment.resolve_engines(),['omlx-ar'])
            self.assertEqual(experiment.resolve_engines(['mtplx-ar']),['mtplx-ar'])
        self.assertEqual(experiment.resolve_engines(['omlx-ar','omlx-ar-native']),['omlx-ar','omlx-ar-native'])
        self.assertEqual(experiment.resolve_engines(['omlx-ar-native','omlx-mtp-native']),['omlx-ar-native','omlx-mtp-native'])
    def test_concurrency_quality_subset_reuses_identical_cold_prompt_payloads(self):
        self.assertTrue(callable(getattr(experiment,'quality_conditions',None)), 'matched quality subset missing')
        from qwen_bench.workloads import quality_tasks
        env={n:{'messages':[{'role':'system','content':n}],'tools':[]} for n in ['hermes','openclaw']}
        conditions=experiment.quality_conditions(env,quality_tasks())
        self.assertEqual(len(conditions[1]),48)
        self.assertEqual(len(conditions[4]),8)
        full={j['id']:j for j in conditions[1]}
        self.assertTrue(all(j==full[j['id']] for j in conditions[4]))
    def test_cache_state_requires_observation(self):
        rows=[{'usage':{'prompt_tokens_details':{'cached_tokens':0}}}]
        self.assertEqual(experiment.cache_evidence(rows,'')['observed'],'cold')
        self.assertEqual(experiment.cache_evidence([{'usage':{}}],'')['observed'],'unverified')
        self.assertEqual(experiment.cache_evidence([{'usage':{}}],'msg="cache hit" total=200 cached=128 left=72')['observed'],'reused')
        self.assertEqual(experiment.cache_evidence([{'usage':{}}],'msg="cache hit" total=200 cached=2 left=198')['observed'],'header_only')
    def test_resume_rejects_failed_uncommitted_and_changed_inputs(self):
        self.assertTrue(callable(getattr(experiment,'load_completed',None)), 'validated checkpoint missing')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'trial.json').write_text(json.dumps({'successful_requests':0}))
            self.assertIsNone(experiment.load_completed(p,'abc'))
            (p/'complete.json').write_text(json.dumps({'input_sha256':'abc','trial_sha256':'wrong'}))
            self.assertIsNone(experiment.load_completed(p,'abc'))
            experiment.pin_inputs(p/'inputs.json',{'prompt':'a'})
            with self.assertRaises(ValueError): experiment.pin_inputs(p/'inputs.json',{'prompt':'b'})
    def test_cold_marker_precedes_private_prefix_and_is_reproducible(self):
        self.assertTrue(callable(getattr(experiment,'isolate_jobs',None)), 'cache isolation missing')
        jobs=[{'id':'x','messages':[{'role':'system','content':'frozen system'},{'role':'user','content':'task'}]}]
        before=copy.deepcopy(jobs)
        a=experiment.isolate_jobs(jobs,3)
        b=experiment.isolate_jobs(jobs,3)
        c=experiment.isolate_jobs(jobs,4)
        self.assertEqual(a,b)
        self.assertNotEqual(a,c)
        self.assertEqual(jobs,before)
        self.assertTrue(a[0]['messages'][0]['content'].endswith('frozen system'))


if __name__=='__main__': unittest.main()
