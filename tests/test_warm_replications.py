import json
from pathlib import Path
import tempfile
import unittest

from test_export_followup_results import write_run, put, read, make_trial, trial_checkpoint, SECRET
from qwen_bench.workloads import performance_tasks, digest


class WarmReplicationsTest(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name);self.output=self.root/'public'
        self.runs=[self.root/name for name in ['20261124-final-warm','20261124-warm-repeat-1','20261124-warm-repeat-2']]
        for repeat,run in enumerate(self.runs):
            write_run(run,'warm')
            envelopes={'synthetic':'private envelopes '+SECRET};put(run/'envelopes.private.json',envelopes)
            frozen=read(run/'frozen-inputs.json');frozen['prompts']=digest(envelopes)
            order=frozen['engines'];frozen['engines']=order[repeat:]+order[:repeat];put(run/'frozen-inputs.json',frozen)
            events=[json.loads(line) for line in (run/'progress.jsonl').read_text().splitlines()]
            events[0]['engines']=frozen['engines']
            (run/'progress.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            for label in frozen['engines']:
                schedule=[('hermes-perf-00','hermes',performance_tasks()[0]),('openclaw-perf-01','openclaw',performance_tasks()[1])]
                make_trial(run,'prefix-prime-'+label+'-process-1',label,1,schedule,'warm')

    def export(self):
        self.assertTrue((Path(__file__).resolve().parents[1]/'scripts/export_warm_replications.py').is_file(),'Warm replication exporter is missing')
        import scripts.export_warm_replications as m
        return m.export_runs(self.runs,self.output)

    def change_trial(self,repeat,name,change):
        directory=self.runs[repeat]/name;trial=read(directory/'trial.json');change(trial);trial_checkpoint(directory,trial)

    def test_three_repetitions_export_numeric_metrics_and_observed_ranges(self):
        for repeat,seconds in enumerate([8.,4.,2.]):
            self.change_trial(repeat,'warm-throughput-mtplx-mtp-c1',lambda t,s=seconds:t.update(makespan_s=s,aggregate_tok_s=160/s))
        self.export()
        data=read(self.output/'measurements.json');summary=read(self.output/'summary.json')
        self.assertEqual(len(data['trials']),45)
        self.assertEqual(sum(len(t['requests']) for t in data['trials']),720)
        self.assertEqual({t['run_id'] for t in data['trials']},{p.name for p in self.runs})
        row=next(r for r in summary['groups'] if r['configuration']=='mtplx-mtp' and r['concurrency']==1)
        self.assertEqual(row['trials'],3);self.assertEqual(row['median_output_tok_s'],40.)
        self.assertEqual(row['output_tok_s_range'],[20.,80.]);self.assertEqual(row['median_makespan_s'],4.)
        self.assertEqual(row['median_requests_s'],4.)
        ar=next(r for r in summary['groups'] if r['configuration']=='mtplx-ar' and r['concurrency']==1)
        self.assertEqual(ar['cache_states'],{'cold':3})
        public=''.join(p.read_text() for p in self.output.glob('*.json'))
        self.assertNotIn(SECRET,public);self.assertNotIn('/Users/',public)

    def test_missing_condition_or_telemetry_is_rejected(self):
        path=self.runs[1]/'warm-throughput-mtplx-mtp-c1/host-telemetry.json';original=path.read_bytes();path.unlink()
        with self.assertRaises(ValueError):self.export()
        self.assertFalse(self.output.exists());path.write_bytes(original)
        (self.runs[2]/'warm-throughput-mtplx-mtp-c4/complete.json').unlink()
        with self.assertRaises(ValueError):self.export()

    def test_changed_source_prompt_tasks_runtime_or_proof_is_rejected(self):
        for filename,change in [
            ('frozen-inputs.json',lambda x:x['source'].update({'qwen_bench/experiment.py':'b'*64})),
            ('envelopes.private.json',lambda x:x.update(synthetic='changed')),
            ('tasks.json',lambda x:x['performance'][0].update(prompt='changed')),
            ('manifest.json',lambda x:x['engines']['omlx-native'].update(mlx='0.32.5')),
            ('mtp-acceptance-proof.json',lambda x:x.update(summary_sha256='c'*64)),
        ]:
            with self.subTest(filename=filename):
                path=self.runs[1]/filename;original=path.read_bytes();value=json.loads(original);change(value);put(path,value)
                try:
                    with self.assertRaises(ValueError):self.export()
                    self.assertFalse(self.output.exists())
                finally:path.write_bytes(original)

    def test_latest_attempt_and_all_restoration_receipts_must_verify(self):
        events=self.runs[1]/'progress.jsonl'
        with events.open('a') as f:f.write(json.dumps({'event':'experiment_start','stage':'warm','engines':read(self.runs[1]/'frozen-inputs.json')['engines'],'receipt':'restore-123.json'})+'\n')
        with self.assertRaises(ValueError):self.export()
        events.write_text('\n'.join(events.read_text().splitlines()[:-1])+'\n')
        put(self.runs[2]/'restore-bad.json',{'restored':True,'restore_errors':[],'config_hashes_changed':['drift']})
        with self.assertRaises(ValueError):self.export()

    def test_payload_or_priming_drift_is_rejected(self):
        for name in ['warm-throughput-mtplx-mtp-c1','prefix-prime-mtplx-mtp-process-1']:
            with self.subTest(name=name):
                self.change_trial(1,name,lambda t:t.update(input_payload_sha256='b'*64))
                with self.assertRaises(ValueError):self.export()
                self.change_trial(1,name,lambda t:t.update(input_payload_sha256=digest(name.replace('mtplx-mtp','configuration'))))

    def test_duplicate_runs_or_unplanned_engine_order_is_rejected(self):
        original=self.runs[:];self.runs[2]=self.runs[1]
        with self.assertRaises(ValueError):self.export()
        self.runs=original
        frozen=read(self.runs[2]/'frozen-inputs.json');frozen['engines']=list(reversed(frozen['engines']));put(self.runs[2]/'frozen-inputs.json',frozen)
        with self.assertRaises(ValueError):self.export()


if __name__=='__main__':unittest.main()
