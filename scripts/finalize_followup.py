"""Finish validated collection, numeric reporting and authorized private publication."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
from qwen_bench.client import save_json
from qwen_bench.host import exclusive_lock
from qwen_bench.report import append_obsidian_report

POST='Two Agents, One Qwen - Batching vs MTP on a Mac Studio'
FINAL='Qwen benchmark - Final comparison'
ARCHIVE='Archive'


def supporting_note(folder: Path, name: str) -> Path:
    return folder / ARCHIVE / (name + '.md')

SNAPSHOT='2026-11-24-final-comparison'
MAIN='20261124-final-main';WARM='20261124-final-warm'
REMOTE='git@github.com:adityataps/local-qwen-benchmark.git'
URL='https://github.com/adityataps/local-qwen-benchmark'
SNAPSHOT_FILES=('measurements.json','provenance.json','quality.json','judge-summary.json',
                'norm-diagnostic.json','actual-agent-integration.json','README.md',
                'throughput.png','warm-throughput.png')


def checkpoint(path,state,**updates):
    if updates.get('status') not in [None,'failed']:state.pop('error',None)
    state.update(updates,updated_utc=datetime.now(timezone.utc).isoformat());save_json(path,state)


def digest_file(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_paths(snapshot,files=None):
    files=SNAPSHOT_FILES if files is None else files
    entries=list(snapshot.iterdir())
    if {p.name for p in entries}!=set(files) or any(not p.is_file() or p.is_symlink() for p in entries):
        raise RuntimeError('Snapshot must contain exactly the approved generated files')
    return [snapshot/name for name in files]


def allowed_paths(snapshot=None,files=None):
    snapshot=SNAPSHOT if snapshot is None else snapshot;files=SNAPSHOT_FILES if files is None else files
    return {'README.md','results/README.md'}|{'results/'+snapshot+'/'+name for name in files}


def dirty_paths(repo):
    paths=set()
    for args in [['git','diff','--name-only'],['git','diff','--cached','--name-only'],['git','ls-files','--others','--exclude-standard']]:
        paths.update(command(args,repo).splitlines())
    return paths


def verify_generated(repo,state,snapshot=None,files=None):
    snapshot=SNAPSHOT if snapshot is None else snapshot
    expected=state.get('generated_files',{})
    if set(expected)!=allowed_paths(snapshot,files):raise RuntimeError('Generated artifact identity is incomplete')
    snapshot_paths(repo/'results'/snapshot,files)
    if dirty_paths(repo)-allowed_paths(snapshot,files):raise RuntimeError('Publishing checkout contains unrelated edits')
    for name,expected_hash in expected.items():
        path=repo/name
        if not path.is_file() or path.is_symlink() or digest_file(path)!=expected_hash:
            raise RuntimeError('Generated artifact changed: '+name)


def git_blob(repo,commit,name):
    result=subprocess.run(['git','show',commit+':'+name],cwd=repo,capture_output=True,check=True)
    return result.stdout


def commit_artifacts(repo,state,status_path,snapshot=None,files=None):
    verify_generated(repo,state,snapshot,files)
    head=command(['git','rev-parse','HEAD'],repo)
    if state.get('result_commit'):
        if head!=state['result_commit']:raise RuntimeError('Publishing HEAD changed after the recorded result commit')
        return head
    base=state['source_commit']
    if head!=base:
        # Recover a commit that succeeded just before the checkpoint write failed.
        changed=set(command(['git','diff','--name-only',base,head],repo).splitlines())
        if command(['git','rev-parse','HEAD^'],repo)!=base or not changed<=allowed_paths(snapshot,files):
            raise RuntimeError('Publishing history changed outside this result transaction')
        for name,expected in state['generated_files'].items():
            if hashlib.sha256(git_blob(repo,head,name)).hexdigest()!=expected:raise RuntimeError('Committed artifact differs from its recorded identity')
    else:
        command(['git','add','--',*sorted(state['generated_files'])],repo)
        staged=set(command(['git','diff','--cached','--name-only'],repo).splitlines())
        if not staged<=allowed_paths(snapshot,files):raise RuntimeError('Unexpected staged publication paths')
        command(['git','diff','--cached','--check'],repo)
        if staged:command(['git','commit','-m','Add completed five-configuration Qwen benchmark results'],repo)
        head=command(['git','rev-parse','HEAD'],repo)
    checkpoint(status_path,state,result_commit=head,status='committed')
    return head


def publish_commit(repo,state,status_path,expected_remote=REMOTE,branch='finish-comparison'):
    if command(['git','remote','get-url','origin'],repo)!=expected_remote:raise RuntimeError('Unexpected publication remote')
    head=command(['git','rev-parse','HEAD'],repo)
    if head!=state['result_commit']:raise RuntimeError('Publishing commit changed')
    env={**os.environ,'GIT_TERMINAL_PROMPT':'0','GIT_SSH_COMMAND':'ssh -o BatchMode=yes -o ConnectTimeout=10'}
    remote=command(['git','ls-remote','origin','refs/heads/main'],repo,env=env).split()[0]
    if remote!=head:
        command(['git','fetch','origin','main'],repo,env=env)
        contains=subprocess.run(['git','merge-base','--is-ancestor',head,remote],cwd=repo,capture_output=True).returncode==0
    else:contains=True
    if contains:
        checkpoint(status_path,state,main_verified=True,commit=head,status='published')
        return head
    if state.get('main_verified'):raise RuntimeError('Remote main no longer contains the previously verified result commit')
    command(['git','push','origin','HEAD:refs/heads/'+branch],repo,env=env)
    checkpoint(status_path,state,branch_pushed=True,status='branch_pushed')
    command(['git','push','origin','HEAD:refs/heads/main'],repo,env=env)
    remote=command(['git','ls-remote','origin','refs/heads/main'],repo,env=env).split()[0]
    if remote!=head:
        command(['git','fetch','origin','main'],repo,env=env)
        command(['git','merge-base','--is-ancestor',head,'origin/main'],repo)
    checkpoint(status_path,state,main_verified=True,commit=head,status='published')
    return head


def require_pipeline(project):
    state=json.loads((project/'pipeline-status.json').read_text())
    if state.get('status')!='complete' or state.get('main_run_id')!=MAIN or state.get('warm_run_id')!=WARM:
        raise RuntimeError('Complete the expected timing/grading pipeline before finalization')
    stages=state.get('stages',[])
    if [s['stage'] for s in stages]!=['main','warm','judge','analysis'] or any(s.get('status')!='complete' or s.get('exit_code')!=0 for s in stages):
        raise RuntimeError('Expected timing, grading and analysis stages are incomplete')
    return state


def edit_note(path,transform,backup):
    before=path.read_text();after=transform(before)
    if after==before:return
    backup.mkdir(parents=True,exist_ok=True,mode=0o700)
    saved=backup/path.name
    if not saved.exists():saved.write_text(before)
    if after.startswith('---\n'):
        end=after.find('\n---',4)
        if end>=0:after=re.sub(r'(?m)^modified:.*$',"modified: '"+datetime.now().astimezone().date().isoformat()+"'",after[:end],count=1)+after[end:]
    temporary=path.with_suffix('.md.benchmark.tmp');temporary.write_text(after)
    if path.read_text()!=before:temporary.unlink();raise RuntimeError('Obsidian note changed during update')
    temporary.replace(path)


def update_vault(vault,snapshot,backup,integration_passed):
    provenance=json.loads((snapshot/'provenance.json').read_text())
    if provenance.get('timing_and_restoration_verified') is not True:raise RuntimeError('Do not update completion notes without verified evidence')
    trials=json.loads((snapshot/'measurements.json').read_text())['trials']
    warm=[t for t in trials if t['condition'].startswith('warm-throughput-')]
    reused=sum(t['cache_state']=='reused' for t in warm)
    blog=vault/'Personal/Blog';folder=blog/POST
    if not (folder/(POST+'.md')).is_file():
        matches=list(blog.rglob(POST+'.md'))
        if len(matches)!=1:raise RuntimeError('Cannot uniquely locate the blog draft')
        folder=matches[0].parent
    backup.mkdir(parents=True,exist_ok=True,mode=0o700)
    report=(snapshot/'README.md').read_text()
    for filename in ['throughput.png','warm-throughput.png']:
        image=snapshot/filename
        if not image.exists():continue
        attachments=vault/'Attachments';attachments.mkdir(exist_ok=True)
        name='Qwen benchmark 2026-11-24 - '+filename
        destination=attachments/name
        if destination.exists() and destination.read_bytes()!=image.read_bytes():
            name='Qwen benchmark 2026-11-24 - '+image.stem+'-'+hashlib.sha256(image.read_bytes()).hexdigest()[:8]+'.png';destination=attachments/name
        if not destination.exists():shutil.copy2(image,destination)
        report=re.sub(r'!\[[^\]]*\]\('+re.escape(filename)+r'\)',lambda _: '![[%s]]'%name,report)
    converted=backup/'final-report-for-vault.md';converted.write_text(report)
    final=supporting_note(folder,FINAL);final.parent.mkdir(parents=True,exist_ok=True)
    if not final.exists():
        day=datetime.now().astimezone().date().isoformat()
        with final.open('x') as f:f.write(f'---\ncreated: \'{day}\'\nmodified: \'{day}\'\ntags:\n  - blog\n  - llm\n  - benchmarks\nstatus: validated\ntype: experiment-results\n---\n\n# {FINAL}\n\nPost: [[{POST}]] · [Private repository]({URL})\n')
    append_obsidian_report(final,converted,'final-snapshot-'+MAIN,backup/'final-note-before-export.md')
    link=f'[[{FINAL}]]'
    def draft(text):
        text=text.replace('The broader Ollama/oMLX/MTPLX comparison remains unfinished.',f'The final five-configuration comparison is complete; see {link} for matched results and limits.')
        text=text.replace('the repeated cross-engine comparison is still pending','the repeated cross-engine comparison is complete in the linked final report')
        text=text.replace('Full-agent-prefix pilots and the repeated matrix are still needed to establish performance effects.','The full-agent-prefix pilots and repeated matrix are complete; their performance results are kept separate from the short DEBUG diagnostic.')
        if link not in text:text+='\n\n## Latest matched comparison\n\n'+link+'\n'
        return text
    edit_note(folder/(POST+'.md'),draft,backup)
    results=supporting_note(folder,'Qwen benchmark - Experiment results')
    if results.exists():
        marker='<!-- final-report-link: '+MAIN+' -->'
        def result_link(text):
            text=text.replace('The broader three-engine study is now running its final pilots and remains unfinished.','The final matched comparison is complete; see '+link+'.')
            text=text.replace('The broader three-engine study remains unfinished.','The final matched comparison is complete; see '+link+'.')
            return text if marker in text else text+'\n\n## Final matched comparison\n\n'+marker+'\n\n'+link+f' · [Numeric snapshot and figures]({URL}/tree/main/results/{SNAPSHOT})\n'
        edit_note(results,result_link,backup)
    remaining=supporting_note(folder,'Qwen benchmark - Remaining tests')
    if remaining.exists():
        def completed(text):
            marker='<!-- final-completion: '+MAIN+' -->'
            if marker in text:return text
            notice='> [!success] Required comparison complete\n> The repeated cold matrix, matched pairs, cache-enabled replay and answer evaluation are complete. See '+link+f'. Reuse was verified in {reused}/{len(warm)} cache-enabled conditions; other counter states remain visible. Optional extensions are separate.\n\n'
            title=re.search(r'^# .+$',text,re.M)
            position=title.end() if title else 0;text=text[:position]+'\n\n'+notice+text[position:]
            if '**Execution started:' in text:text=text.replace('**Execution started:','## Prior execution notes (preserved history)\n\n**Execution started:',1)
            done=('Pin and record the same checkpoint','Run MTPLX AR and MTP depth 3','Finish five matched repetitions',
                  'Record actual drafted/accepted tokens','Pilot the full 16-job','Require zero long-prefix reuse',
                  'If the pilot passes, complete','Generate the missing MTPLX and Ollama quality responses',
                  'Run the same local integer/JSON checks','Grade screened synthetic/redacted','Report denominators',
                  'Establish genuine accepted draft tokens','At concurrency 2/4, inspect scheduler/request-level evidence',
                  'Once acceptance is established, run matched oMLX')
            lines=[]
            for line in text.splitlines():
                if line.startswith('- [ ] '):
                    item=line[6:]
                    if any(item.startswith(prefix) for prefix in done):line='- [x] '+item
                    elif item.startswith('Run the separate warm-prefix chat replay'):
                        line=f'- [x] Run the separate cache-enabled chat replay; observed reuse in {reused}/{len(warm)} conditions, with all counter states retained.'
                    elif item.startswith('If isolation cannot be achieved'):
                        line='- Not applicable: the cold-isolation gate passed. The cache-enabled fallback was not needed.'
                    elif item.startswith('Use bounded synthetic deterministic probes') or item.startswith('Compare known-working MTPLX draft/target behavior'):
                        line='- The source/norm-vector audit and positive live head acceptance resolved zero acceptance; an additional per-token differential trace was not run.'
                lines.append(line)
            text='\n'.join(lines)+'\n'
            text+='\n'+marker+'\n\nFinal result: '+link+'. No alternate checkpoint was needed. The separate restricted file-tool integration '+('passed' if integration_passed else 'did not fully pass')+'; full-workspace, GUI and broader-tool validation remain optional.\n'
            return text
        edit_note(remaining,completed,backup)
    research=supporting_note(folder,'Qwen benchmark - Research')
    if research.exists():
        marker='<!-- final-research: '+MAIN+' -->'
        edit_note(research,lambda text:text if marker in text else text+'\n\n## Final matched comparison — November 24, 2026\n\n'+marker+'\n\n'+link+' records the completed post-template cold matrix, separate cache-enabled replay and answer evaluation. The earlier pilot, zero-acceptance and metadata-repair passages above are preserved as historical investigation. The norm convention was repaired without changing tensor files.\n',backup)
    return final


def command(args,cwd,timeout=300,env=None):
    result=subprocess.run(args,cwd=cwd,env=env,capture_output=True,text=True,timeout=timeout)
    if result.returncode:raise RuntimeError('Command failed: '+str(args[0])+'; '+result.stderr[-1500:])
    return result.stdout.strip()


def prepare_artifacts(project,state,status_path):
    from scripts.export_followup_results import export_results
    from scripts.build_followup_report import build
    integration=project/'runs/20261124-actual-agent-integration/summary.json'
    snapshot=SOURCE/'results'/SNAPSHOT
    with TemporaryDirectory(prefix='.finalization-check-',dir=project/'runs'/MAIN) as temporary:
        expected=Path(temporary)/'snapshot'
        export_results(project/'runs'/MAIN,project/'runs'/WARM,expected,
                       project/'runs/20261124-omlx-mtp-norm-diagnostic',integration)
        build(expected);paths=snapshot_paths(expected)
        generated={str(Path('results')/SNAPSHOT/path.name):digest_file(path) for path in paths}
        base_docs={name:git_blob(SOURCE,state['source_commit'],name) for name in ['README.md','results/README.md']}
        readme=base_docs['README.md'].decode()
        old='**Completed:** the oMLX native-kernel comparison and an isolated MTP metadata-repair smoke test. **Still open:** the complete Ollama/oMLX/MTPLX comparison, Ollama cold-cache isolation, and productive MTP decoding in oMLX.'
        new=f'**Completed:** the [five-configuration matched comparison](results/{SNAPSHOT}/README.md), cold/cache-enabled replay, answer evaluation, and a productive MTP norm-convention diagnostic. Historical studies and the restricted actual-agent integration outcome remain separately labelled.'
        readme=readme.replace(old,new)
        if f'results/{SNAPSHOT}/README.md' not in readme:readme+='\n\n'+new+'\n'
        index=base_docs['results/README.md'].decode()
        if SNAPSHOT not in index:index+=f'\n- [Final five-configuration comparison]({SNAPSHOT}/README.md): post-template isolation, native oMLX AR/MTP, serial MTPLX AR/MTP, installed Ollama default speculation, and answer evaluation.\n'
        docs={'README.md':readme.encode(),'results/README.md':index.encode()}
        generated.update({name:hashlib.sha256(data).hexdigest() for name,data in docs.items()})
        if state.get('generated_files') and state['generated_files']!=generated:
            raise RuntimeError('Validated artifact identity changed; preserve the prior snapshot for investigation')
        if snapshot.exists():
            for entry in snapshot.iterdir():
                if entry.name not in SNAPSHOT_FILES or not entry.is_file() or entry.is_symlink():
                    raise RuntimeError('Unexpected existing snapshot entry')
        checkpoint(status_path,state,generated_files=generated,status='artifacts_verified')
        snapshot.mkdir(parents=True,exist_ok=True)
        for path in paths:
            target=snapshot/path.name
            if target.exists():
                if digest_file(target)!=generated[str(Path('results')/SNAPSHOT/path.name)]:
                    raise RuntimeError('Existing generated file differs: '+path.name)
            else:shutil.copy2(path,target)
        for name,data in docs.items():
            target=SOURCE/name
            if target.read_bytes() not in [base_docs[name],data]:raise RuntimeError('Unrelated edit in '+name)
            target.write_bytes(data)
    verify_generated(SOURCE,state)
    for path in snapshot_paths(snapshot):
        if path.suffix in ['.json','.md'] and re.search(r'/Users/|/private/|sk-ant-|Bearer ',path.read_text()):
            raise RuntimeError('Unexpected private data in numeric snapshot')
    return snapshot


def finish(project,publish=False):
    from scripts.check_agent_integration import verify_saved_integration
    from nbclient import NotebookClient
    import nbformat
    require_pipeline(project)
    if command(['git','remote','get-url','origin'],SOURCE)!=REMOTE:raise RuntimeError('Unexpected publication remote')
    if command(['git','branch','--show-current'],SOURCE)!='finish-comparison':raise RuntimeError('Unexpected publishing branch')
    status_path=project/'postprocessing-status.json'
    state=json.loads(status_path.read_text()) if status_path.exists() else {}
    pipeline_sha=digest_file(project/'pipeline-status.json')
    if not state.get('source_commit'):
        if dirty_paths(SOURCE):raise RuntimeError('Publishing checkout has pre-existing changes')
        state={'status':'postprocessing','pid':os.getpid(),'main_run_id':MAIN,
               'source_commit':command(['git','rev-parse','HEAD'],SOURCE),'pipeline_sha256':pipeline_sha}
        checkpoint(status_path,state)
    if state.get('pipeline_sha256')!=pipeline_sha:raise RuntimeError('Completed pipeline identity changed')
    if dirty_paths(SOURCE)-allowed_paths():raise RuntimeError('Publishing checkout has unrelated edits')
    evidence=project/'runs'/MAIN
    try:
        with exclusive_lock(project/'pipeline.lock'):
            integration=project/'runs/20261124-actual-agent-integration/summary.json'
            if not integration.exists():
                env={**os.environ,'BENCH_STAGE':'agent-integration','BENCH_PROJECT':str(project),'BENCH_RUN_ID':'20261124-actual-agent-integration'}
                with exclusive_lock(Path.home()/'.local/share/qwen-serving-benchmark.lock'):
                    result=subprocess.run([sys.executable,str(SOURCE/'scripts/run_agent_integration_notebook.py')],cwd=SOURCE,env=env,capture_output=True,text=True,timeout=660)
                (project/'agent-integration-notebook.log').write_text(result.stdout+'\n'+result.stderr)
            checked=verify_saved_integration(project,integration)
            checkpoint(status_path,state,integration_status=checked['status'],status='integration_verified')
            snapshot=prepare_artifacts(project,state,status_path)
            if not state.get('validation_complete'):
                notebook=nbformat.read(SOURCE/'notebooks/Results.ipynb',as_version=4);nbformat.validate(notebook)
                if any(c.get('outputs') or c.get('execution_count') is not None for c in notebook.cells if c.cell_type=='code'):
                    raise RuntimeError('Source analysis notebook has executed outputs')
                NotebookClient(notebook,timeout=180,kernel_name='qwen-benchmark',resources={'metadata':{'path':str(SOURCE)}}).execute()
                nbformat.write(notebook,evidence/'Results-executed.ipynb')
                command([sys.executable,'-m','unittest','discover','-s','tests'],SOURCE,timeout=180)
                checkpoint(status_path,state,validation_complete=True,status='validated_ready_to_publish')
            if publish:
                commit_artifacts(SOURCE,state,status_path)
                publish_commit(SOURCE,state,status_path)
                final=update_vault(Path.home()/'Local/Obsidian Vault',snapshot,evidence/'obsidian-backups',state['integration_status']=='complete')
                checkpoint(status_path,state,status='complete',report_url=URL+'/blob/main/results/'+SNAPSHOT+'/README.md',obsidian_note=str(final))
    except BaseException as exc:
        checkpoint(status_path,state,status='failed',error=type(exc).__name__+': '+str(exc));raise
    return state


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--watch',action='store_true');parser.add_argument('--publish',action='store_true')
    args=parser.parse_args();project=args.project.resolve()
    if not args.execute:
        path=project/'postprocessing-status.json';print(path.read_text() if path.exists() else '{"status":"not started"}');return
    source_hash=digest_file(Path(__file__));queued_commit=command(['git','rev-parse','HEAD'],SOURCE)
    with exclusive_lock(project/'finalization.lock'):
        if args.watch:
            status_path=project/'postprocessing-status.json'
            saved=json.loads(status_path.read_text()) if status_path.exists() else {}
            checkpoint(status_path,saved,status='waiting_for_pipeline',pid=os.getpid(),main_run_id=MAIN)
            deadline=time.monotonic()+36*3600
            while True:
                path=project/'pipeline-status.json';state=json.loads(path.read_text()) if path.exists() else {}
                if state.get('status')=='complete':break
                if state.get('status')=='failed':
                    checkpoint(status_path,saved,status='stopped_pipeline_failed')
                    raise RuntimeError('Timing/grading pipeline failed; finalization stopped')
                if time.monotonic()>deadline:
                    checkpoint(status_path,saved,status='stopped_timeout')
                    raise TimeoutError('Pipeline completion deadline')
                time.sleep(30)
        if digest_file(Path(__file__))!=source_hash or command(['git','rev-parse','HEAD'],SOURCE)!=queued_commit:
            raise RuntimeError('Finalizer source changed while waiting; restart explicitly')
        print(json.dumps(finish(project,args.publish),indent=2))


if __name__=='__main__':main()
