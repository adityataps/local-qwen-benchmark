import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import hashlib
import shutil
from unittest.mock import patch,Mock


class WarmFinalizationTest(unittest.TestCase):
    def module(self):
        path=Path(__file__).resolve().parents[1]/'scripts/finalize_warm_replications.py'
        self.assertTrue(path.is_file(),'Warm follow-up finalizer is missing')
        spec=importlib.util.spec_from_file_location('warm_finalizer',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

    def test_collection_requires_exact_successful_probe_and_both_warm_stages(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=root/'replication-status.json'
            state={'status':'running','stages':[]};path.write_text(json.dumps(state))
            with self.assertRaises(RuntimeError):m.require_collection(root)
            state['status']='collected';path.write_text(json.dumps(state))
            with self.assertRaises(RuntimeError):m.require_collection(root)
            state.update(integration_run_id='20261124-actual-agent-integration-rerun',warm_run_ids=['20261124-warm-repeat-1','20261124-warm-repeat-2'],stages=[
                {'stage':'agent-integration','status':'complete','run_id':'20261124-actual-agent-integration-rerun'},
                {'stage':'warm-repeat-1','status':'complete','run_id':'20261124-warm-repeat-1'},
                {'stage':'warm-repeat-2','status':'complete','run_id':'20261124-warm-repeat-2'}])
            path.write_text(json.dumps(state));self.assertEqual(m.require_collection(root),state)
            state['stages'][-1]['status']='failed';path.write_text(json.dumps(state))
            with self.assertRaises(RuntimeError):m.require_collection(root)

    def test_vault_followup_preserves_original_history_and_is_idempotent(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);vault=root/'vault';post=vault/'Personal/Blog'/m.POST;post.mkdir(parents=True);archive=post/'Archive';archive.mkdir()
            for name in [m.POST,'Qwen benchmark - Experiment results','Qwen benchmark - Research','Qwen benchmark - Remaining tests']:
                ((post if name==m.POST else archive)/(name+'.md')).write_text("---\nstatus: research-draft\ncreated: '2026-11-21'\nmodified: '2026-11-21'\n---\n\nOriginal failed probe and first-run result remain.\n- [ ] Unrelated optional extension\n")
            snapshot=root/'snapshot';snapshot.mkdir();(snapshot/'README.md').write_text('# Follow-up\n\nMeasured follow-up.\n\n![Plot](throughput.png)\n')
            (snapshot/'throughput.png').write_bytes(b'standalone chart')
            m.update_vault(vault,snapshot,root/'backup');m.update_vault(vault,snapshot,root/'backup')
            draft=(post/(m.POST+'.md')).read_text()
            self.assertIn('Original failed probe',draft);self.assertIn('status: research-draft',draft)
            self.assertIn('- [ ] Unrelated optional extension',draft)
            self.assertEqual((archive/(m.NOTE+'.md')).read_text().count('Measured follow-up.'),1)
            self.assertEqual(list(post.glob('Qwen benchmark - *.md')),[])
            self.assertIn('![[Qwen benchmark 2026-11-24 - warm-replication.png]]',(archive/(m.NOTE+'.md')).read_text())

    def test_verified_export_resumes_after_commit_checkpoint_loss_and_vault_interruption(self):
        import nbformat
        from test_finalize_followup import FinalizeFollowupTest
        from test_warm_replications import WarmReplicationsTest
        from scripts.check_agent_integration import outcome,pipeline_digest
        m=self.module();fixture=WarmReplicationsTest();fixture.setUp();self.addCleanup(fixture.doCleanups)
        root=fixture.root;project=root/'raw';runs=project/'runs';runs.mkdir(parents=True)
        for run in fixture.runs:shutil.move(str(run),runs/run.name)
        main=runs/'20261124-final-main';main.mkdir()
        (main/'restore-1.json').write_text(json.dumps({'restored':True,'restore_errors':[],'config_hashes_changed':[]}))
        (project/'pipeline-status.json').write_text(json.dumps({'status':'complete','main_run_id':main.name,'warm_run_id':m.RUN_IDS[0]}))
        probe=runs/m.PROBE;probe.mkdir()
        config={'config_hashes':{'/Users/synthetic/.hermes/config.yaml':'a'*64,'/Users/synthetic/.openclaw/openclaw.json':'b'*64}}
        for phase in ['before','after']:(probe/f'configuration-{phase}.private.json').write_text(json.dumps(config))
        for i,profile in enumerate(['hermes','openclaw']):
            workspace=probe/profile;workspace.mkdir();value=profile.upper()+'-'+('a' if i==0 else 'b')*32
            file=workspace/'input.json';file.write_text(json.dumps({'result':value}))
            (workspace/'launch.private.json').write_text(json.dumps({'returncode':0,'timed_out':False,'end_to_end_s':5.}))
            (workspace/'relay.private.json').write_text(json.dumps({'fixture_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                'first_dispatch_offset_s':1.+i*.001,'requests':[
                    {'allowed':True,'has_tool_result':False,'contains_fixture':False,'fixture_in_tool_result':False},
                    {'allowed':True,'has_tool_result':True,'contains_fixture':True,'fixture_in_tool_result':True}]}))
            (workspace/('result.private.json' if profile=='hermes' else 'stdout.private.log')).write_text(json.dumps(
                {'final_response':value} if profile=='hermes' else {'final':value,'ok':True,'status':'ok'}))
        (probe/'summary.json').write_text(json.dumps({**outcome(probe,pipeline_digest(project)),'started_utc':'start','finished_utc':'finish'}))
        (project/'replication-status.json').write_text(json.dumps({'status':'collected','integration_run_id':m.PROBE,'warm_run_ids':list(m.RUN_IDS[1:]),'stages':[
            {'stage':name,'status':'complete','run_id':run} for name,run in [('agent-integration',m.PROBE),('warm-repeat-1',m.RUN_IDS[1]),('warm-repeat-2',m.RUN_IDS[2])]]}))
        repo,bare,git=FinalizeFollowupTest().git_fixture(root);git('switch','-c',m.BRANCH)
        (repo/'notebooks').mkdir();nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('1')]),repo/'notebooks/WarmReplication.ipynb')
        git('add','.');git('commit','-m','notebook source')
        vault=root/'vault';post=vault/'Personal/Blog'/m.POST;post.mkdir(parents=True);(post/(m.POST+'.md')).write_text('# User draft\n\nKeep this.\n')
        original_command=m.command;original_publish=m.publish_commit;original_update=m.update_vault;calls=[]
        def command(args,*a,**kw):return '' if args[1:4]==['-m','unittest','discover'] else original_command(args,*a,**kw)
        def update(*args):
            note=original_update(vault,*args[1:]);calls.append(note)
            if len(calls)==1:raise OSError('interrupted after vault write')
            return note
        with patch.object(m,'SOURCE',repo),patch.object(m,'REMOTE',str(bare)),patch.object(m,'command',side_effect=command),patch(
                'nbclient.NotebookClient',return_value=Mock()),patch.object(m,'publish_commit',side_effect=lambda *a,**kw:original_publish(*a,expected_remote=str(bare),**kw)),patch.object(m,'update_vault',side_effect=update):
            preview=m.finish(project,False);self.assertEqual(preview['status'],'validated_ready_to_publish')
            path=project/'replication-postprocessing-status.json'
            m.commit_artifacts(repo,preview,path,m.SNAPSHOT,m.FILES)
            preview.pop('result_commit');path.write_text(json.dumps(preview))
            with self.assertRaisesRegex(OSError,'interrupted after vault write'):m.finish(project,True)
            completed=m.finish(project,True)
            self.assertEqual(completed['status'],'complete');self.assertNotIn('error',completed)
            self.assertEqual(git('rev-list','--count','HEAD'),'3')
            self.assertEqual(calls[0],calls[1]);self.assertEqual(calls[1].read_text().count('<!-- benchmark-run: warm-replication-20261124 -->'),1)
            self.assertIn('Keep this.',(post/(m.POST+'.md')).read_text())
            self.assertEqual(list(post.glob('Qwen benchmark - *.md')),[]);self.assertTrue((post/'Archive'/(m.NOTE+'.md')).is_file())


if __name__=='__main__':unittest.main()
