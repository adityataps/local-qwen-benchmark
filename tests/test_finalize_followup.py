import importlib.util
import json
import hashlib
from pathlib import Path
import subprocess
import shlex
import tempfile
import unittest
from unittest.mock import patch, Mock


class FinalizeFollowupTest(unittest.TestCase):
    def git_fixture(self,root):
        bare=root/'remote.git';repo=root/'repo';repo.mkdir()
        def git(*args):return subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,check=True).stdout.strip()
        subprocess.run(['git','init','--bare',str(bare)],capture_output=True,check=True)
        git('init','-b','finish-comparison');git('config','user.name','Benchmark Test');git('config','user.email','test@example.invalid');git('config','commit.gpgsign','false')
        (repo/'README.md').write_text('source\n');(repo/'results').mkdir();(repo/'results/README.md').write_text('index\n')
        git('add','.');git('commit','-m','base');git('remote','add','origin',str(bare));git('push','origin','HEAD:main','HEAD:finish-comparison')
        return repo,bare,git

    def test_exact_snapshot_file_allowlist_rejects_extra_and_symlink(self):
        m=self.module();self.assertTrue(callable(getattr(m,'snapshot_paths',None)))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in m.SNAPSHOT_FILES:(root/name).write_bytes(b'generated')
            self.assertEqual(len(m.snapshot_paths(root)),len(m.SNAPSHOT_FILES))
            (root/'debug.txt').write_text('private request')
            with self.assertRaises(RuntimeError):m.snapshot_paths(root)
            (root/'debug.txt').unlink();(root/'README.md').unlink();(root/'README.md').symlink_to(root/'provenance.json')
            with self.assertRaises(RuntimeError):m.snapshot_paths(root)

    def test_commit_and_publication_resume_after_main_push_rejection(self):
        m=self.module();self.assertTrue(callable(getattr(m,'commit_artifacts',None)))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);repo,bare,git=self.git_fixture(root);base=git('rev-parse','HEAD')
            snapshot=repo/'results'/m.SNAPSHOT;snapshot.mkdir()
            expected={}
            for name in m.SNAPSHOT_FILES:
                p=snapshot/name;p.write_bytes(b'generated '+name.encode());expected[str(p.relative_to(repo))]=hashlib.sha256(p.read_bytes()).hexdigest()
            for name in ['README.md','results/README.md']:expected[name]=hashlib.sha256((repo/name).read_bytes()).hexdigest()
            state={'source_commit':base,'generated_files':expected};path=root/'state.json'
            head=m.commit_artifacts(repo,state,path)
            self.assertNotEqual(head,base)
            self.assertEqual(m.commit_artifacts(repo,state,path),head)
            flag=root/'reject-once'
            hook=bare/'hooks/pre-receive';hook.write_text('#!/bin/sh\nwhile read old new ref; do\n if [ "$ref" = refs/heads/main ] && [ ! -f '+shlex.quote(str(flag))+' ]; then touch '+shlex.quote(str(flag))+'; exit 1; fi\ndone\n')
            hook.chmod(0o755)
            with self.assertRaises(RuntimeError):m.publish_commit(repo,state,path,expected_remote=str(bare))
            self.assertEqual(subprocess.run(['git','--git-dir',str(bare),'rev-parse','refs/heads/main'],capture_output=True,text=True,check=True).stdout.strip(),base)
            self.assertEqual(m.publish_commit(repo,state,path,expected_remote=str(bare)),head)
            self.assertTrue(json.loads(path.read_text())['main_verified'])
            self.assertEqual(git('rev-list','--count','HEAD'),'2')
            self.assertEqual(m.publish_commit(repo,state,path,expected_remote=str(bare)),head)

    def module(self):
        path=Path(__file__).resolve().parents[1]/'scripts/finalize_followup.py'
        self.assertTrue(path.exists(),'completion controller missing')
        spec=importlib.util.spec_from_file_location('finalize',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_distinct_followup_contract_publishes_only_its_named_files_and_branch(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);repo,bare,git=self.git_fixture(root)
            git('switch','-c','warm-replication-agent-fix')
            snapshot='2026-11-24-warm-replication';files=('measurements.json','summary.json','README.md','throughput.png')
            folder=repo/'results'/snapshot;folder.mkdir()
            for name in files:(folder/name).write_bytes(b'follow-up artifact '+name.encode())
            names={'README.md','results/README.md'}|{'results/'+snapshot+'/'+name for name in files}
            state={'source_commit':git('rev-parse','HEAD'),'generated_files':{name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in names}}
            path=root/'state.json'
            head=m.commit_artifacts(repo,state,path,snapshot=snapshot,files=files)
            m.publish_commit(repo,state,path,expected_remote=str(bare),branch='warm-replication-agent-fix')
            self.assertTrue(state['main_verified'])
            self.assertEqual(subprocess.run(['git','--git-dir',str(bare),'rev-parse','refs/heads/warm-replication-agent-fix'],capture_output=True,text=True,check=True).stdout.strip(),head)
            self.assertNotEqual(subprocess.run(['git','--git-dir',str(bare),'rev-parse','refs/heads/finish-comparison'],capture_output=True,text=True,check=True).stdout.strip(),head)
            self.assertEqual(set(git('show','--pretty=','--name-only','HEAD').splitlines()),{'results/'+snapshot+'/'+name for name in files})

    def test_incomplete_pipeline_is_rejected_before_postprocessing(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'pipeline-status.json').write_text(json.dumps({'status':'running'}))
            with self.assertRaises(RuntimeError):m.require_pipeline(root)
            self.assertEqual({p.name for p in root.iterdir()},{'pipeline-status.json'})

    def test_preview_then_publish_resumes_after_vault_write_without_duplicate_commit(self):
        import nbformat
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);repo,bare,git=self.git_fixture(root)
            notebooks=repo/'notebooks';notebooks.mkdir()
            nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('1')]),notebooks/'Results.ipynb')
            git('add','.');git('commit','-m','analysis source')
            project=root/'raw';evidence=project/'runs'/m.MAIN;evidence.mkdir(parents=True)
            (project/'pipeline-status.json').write_text(json.dumps({'status':'complete','main_run_id':m.MAIN,
                'warm_run_id':m.WARM,'stages':[{'stage':s,'status':'complete','exit_code':0} for s in ['main','warm','judge','analysis']]}))
            integration=project/'runs/20261124-actual-agent-integration';integration.mkdir()
            (integration/'summary.json').write_text('{}')
            vault=root/'vault';post=vault/'Personal/Blog'/m.POST;post.mkdir(parents=True)
            (post/(m.POST+'.md')).write_text('# My draft\n\nKeep my prose.\n')
            def export(main,warm,output,diagnostic,receipt):
                output.mkdir()
                for name in m.SNAPSHOT_FILES:
                    if name.endswith('.json'):(output/name).write_text(json.dumps(
                        {'timing_and_restoration_verified':True} if name=='provenance.json' else {'trials':[]}))
            def build(output):
                (output/'README.md').write_text('# Matched comparison\n\nEvidence.\n')
                for name in ['throughput.png','warm-throughput.png']:(output/name).write_bytes(b'chart')
            original_command=m.command
            def command(args,*a,**kw):
                return '' if args[1:4]==['-m','unittest','discover'] else original_command(args,*a,**kw)
            calls=[];original_vault=m.update_vault;original_publish=m.publish_commit
            def write_vault(*args):
                final=original_vault(vault,*args[1:]);calls.append(final)
                if len(calls)==1:raise OSError('interrupted after writing notes')
                return final
            with patch.object(m,'SOURCE',repo),patch.object(m,'REMOTE',str(bare)),patch.object(m,'command',side_effect=command),patch(
                    'scripts.check_agent_integration.verify_saved_integration',return_value={'status':'complete'}) as verify,patch(
                    'scripts.export_followup_results.export_results',side_effect=export),patch(
                    'scripts.build_followup_report.build',side_effect=build),patch('nbclient.NotebookClient',return_value=Mock()) as execute,patch.object(
                    m,'publish_commit',side_effect=lambda *args:original_publish(*args,expected_remote=str(bare))),patch.object(
                    m,'update_vault',side_effect=write_vault):
                preview=m.finish(project,publish=False)
                self.assertEqual(preview['status'],'validated_ready_to_publish')
                self.assertNotIn('result_commit',preview)
                with self.assertRaisesRegex(OSError,'interrupted'):m.finish(project,publish=True)
                saved=json.loads((project/'postprocessing-status.json').read_text())
                self.assertTrue(saved['main_verified']);head=saved['result_commit']
                completed=m.finish(project,publish=True)
                self.assertEqual(completed['status'],'complete')
                self.assertNotIn('error',completed)
                self.assertEqual(completed['result_commit'],head)
                self.assertEqual(git('rev-list','--count','HEAD'),'3')
                self.assertEqual(verify.call_count,3);self.assertEqual(execute.call_count,1)
                self.assertEqual(calls[0],calls[1])
                self.assertEqual(calls[1].read_text().count('Evidence.'),1)
                self.assertIn('Keep my prose.',(post/(m.POST+'.md')).read_text())
                self.assertEqual(list(post.glob('Qwen benchmark - *.md')),[]);self.assertTrue((post/'Archive'/(m.FINAL+'.md')).is_file())

    def test_vault_export_preserves_draft_and_is_idempotent(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);vault=root/'vault';post=vault/'Personal/Blog'/m.POST
            post.mkdir(parents=True);archive=post/'Archive';archive.mkdir();snapshot=root/'snapshot';snapshot.mkdir();backup=root/'backup'
            (snapshot/'README.md').write_text('# Final evidence\n\nNumeric comparison.\n')
            draft=post/(m.POST+'.md');original="---\ncreated: '2026-11-21'\nmodified: '2026-11-21'\nstatus: research-draft\n---\n\nUser draft stays.\n"
            draft.write_text(original)
            (archive/'Qwen benchmark - Experiment results.md').write_text('# Results\n\nOld observations stay.\n')
            (snapshot/'provenance.json').write_text(json.dumps({'timing_and_restoration_verified':True}))
            (snapshot/'measurements.json').write_text(json.dumps({'trials':[{'condition':'warm-throughput-mtplx-ar-c1','cache_state':'cold'}]}))
            (archive/'Qwen benchmark - Remaining tests.md').write_text('# Remaining\n\nPilot history stays.\n- [ ] Finish five matched repetitions of the singleton and pair cases.\n- [ ] Unrelated user task\n- [ ] If isolation cannot be achieved, document limitation.\n- [ ] Run the separate warm-prefix chat replay with verified reuse.\n\n## Optional deployment checks\n\n- [ ] Higher concurrency\n')
            (archive/'Qwen benchmark - Research.md').write_text('# Research\n\nOld investigation stays.\n')
            m.update_vault(vault,snapshot,backup,True)
            m.update_vault(vault,snapshot,backup,True)
            self.assertIn('User draft stays.',draft.read_text())
            self.assertIn('status: research-draft',draft.read_text())
            self.assertIn("created: '2026-11-21'",draft.read_text())
            self.assertEqual((archive/(m.FINAL+'.md')).read_text().count('Numeric comparison.'),1)
            self.assertEqual((backup/draft.name).read_text(),original)
            self.assertEqual(list(post.glob('Qwen benchmark - *.md')),[])
            plan=(archive/'Qwen benchmark - Remaining tests.md').read_text()
            self.assertIn('- [x] Finish five matched repetitions',plan);self.assertIn('- [ ] Higher concurrency',plan)
            self.assertIn('- [ ] Unrelated user task',plan)
            self.assertNotIn('- [x] If isolation cannot',plan)
            self.assertNotIn('- [x] Run the separate warm-prefix chat replay with verified reuse',plan)
            self.assertIn('Pilot history stays.',plan)
            research=(archive/'Qwen benchmark - Research.md').read_text()
            self.assertIn('Old investigation stays.',research);self.assertIn(m.FINAL,research)


if __name__=='__main__':unittest.main()
