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
SNAPSHOT='2026-11-24-final-comparison'
MAIN='20261124-final-main';WARM='20261124-final-warm'
REMOTE='git@github.com:adityataps/local-qwen-benchmark.git'
URL='https://github.com/adityataps/local-qwen-benchmark'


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
    final=folder/(FINAL+'.md')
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
    results=folder/'Qwen benchmark - Experiment results.md'
    if results.exists():
        marker='<!-- final-report-link: '+MAIN+' -->'
        def result_link(text):
            text=text.replace('The broader three-engine study is now running its final pilots and remains unfinished.','The final matched comparison is complete; see '+link+'.')
            text=text.replace('The broader three-engine study remains unfinished.','The final matched comparison is complete; see '+link+'.')
            return text if marker in text else text+'\n\n## Final matched comparison\n\n'+marker+'\n\n'+link+f' · [Numeric snapshot and figures]({URL}/tree/main/results/{SNAPSHOT})\n'
        edit_note(results,result_link,backup)
    remaining=folder/'Qwen benchmark - Remaining tests.md'
    if remaining.exists():
        def completed(text):
            notice='> [!success] Required comparison complete\n> Cold repeated timing, matched mixed-agent pairs, cache-enabled replay, objective checks, Claude grading and numeric reporting are complete. See '+link+'. Optional extensions below remain separate.\n\n'
            if notice not in text:
                position=text.find('\n',text.find('# Qwen benchmark'))
                text=text[:position+1]+'\n'+notice+text[position+1:]
            start=text.find('**Execution started:');end=text.find('## Already complete',start)
            if start>=0 and end>start:
                text=text[:start]+'**Completed November 24, 2026.** All five configurations finished the required matrix and grading. The full comparison and recorded integration outcome are in '+link+'. No alternate checkpoint was needed after the norm-convention repair.\n\n'+text[end:]
            boundary=text.find('## Optional deployment checks')
            if boundary>=0:text=text[:boundary].replace('- [ ]','- [x]')+text[boundary:]
            if integration_passed:text=text.replace('- [ ] Repeat bounded actual Hermes + OpenClaw agent tasks together','- [x] Repeat bounded actual Hermes + OpenClaw agent tasks together')
            marker='<!-- final-completion: '+MAIN+' -->'
            if marker not in text:text+='\n\n'+marker+'\n\nFinal result: '+link+'. The current checkpoint validated MTP head acceptance, so the alternate-checkpoint download was unnecessary. Actual-agent read-only integration: '+('passed.' if integration_passed else 'did not fully pass; see the recorded outcome, separately from the serving benchmark.')+'\n'
            return text
        edit_note(remaining,completed,backup)
    return final


def command(args,cwd,timeout=300,env=None):
    result=subprocess.run(args,cwd=cwd,env=env,capture_output=True,text=True,timeout=timeout)
    if result.returncode:raise RuntimeError('Command failed: '+str(args[0])+'; '+result.stderr[-1500:])
    return result.stdout.strip()


def finish(project,publish=False):
    from scripts.export_followup_results import export_results
    from scripts.build_followup_report import build
    from nbclient import NotebookClient
    import nbformat
    require_pipeline(project)
    if command(['git','status','--porcelain'],SOURCE):raise RuntimeError('Publishing checkout has existing changes')
    if command(['git','remote','get-url','origin'],SOURCE)!=REMOTE:raise RuntimeError('Unexpected publication remote')
    if command(['git','branch','--show-current'],SOURCE)!='finish-comparison':raise RuntimeError('Unexpected publishing branch')
    evidence=project/'runs'/MAIN;status={'status':'postprocessing','pid':os.getpid(),'main_run_id':MAIN}
    status_path=project/'postprocessing-status.json'
    def save():status['updated_utc']=datetime.now(timezone.utc).isoformat();save_json(status_path,status)
    try:
        save()
        with exclusive_lock(project/'pipeline.lock'):
            integration=project/'runs/20261124-actual-agent-integration/summary.json'
            if not integration.exists():
                env={**os.environ,'BENCH_STAGE':'agent-integration','BENCH_PROJECT':str(project),'BENCH_RUN_ID':'20261124-actual-agent-integration'}
                with exclusive_lock(Path.home()/'.local/share/qwen-serving-benchmark.lock'):
                    result=subprocess.run([sys.executable,str(SOURCE/'scripts/run_agent_integration_notebook.py')],cwd=SOURCE,env=env,capture_output=True,text=True,timeout=660)
                (project/'agent-integration-notebook.log').write_text(result.stdout+'\n'+result.stderr)
            if not integration.exists():raise RuntimeError('Actual-agent check produced no outcome; preserve benchmark and inspect the probe log')
            snapshot=SOURCE/'results'/SNAPSHOT
            export_results(project/'runs'/MAIN,project/'runs'/WARM,snapshot,project/'runs/20261124-omlx-mtp-norm-diagnostic',integration)
            build(snapshot)
            for path in snapshot.iterdir():
                if path.suffix in ['.json','.md'] and re.search(r'/Users/|/private/|sk-ant-|Bearer ',path.read_text()):raise RuntimeError('Unexpected private data in numeric snapshot')
            notebook=nbformat.read(SOURCE/'notebooks/Results.ipynb',as_version=4);nbformat.validate(notebook)
            if any(c.get('outputs') or c.get('execution_count') is not None for c in notebook.cells if c.cell_type=='code'):raise RuntimeError('Source analysis notebook has executed outputs')
            NotebookClient(notebook,timeout=180,kernel_name='qwen-benchmark',resources={'metadata':{'path':str(SOURCE)}}).execute()
            nbformat.write(notebook,evidence/'Results-executed.ipynb')
            command([sys.executable,'-m','unittest','discover','-s','tests'],SOURCE,timeout=180)
            readme=SOURCE/'README.md';text=readme.read_text()
            old='**Completed:** the oMLX native-kernel comparison and an isolated MTP metadata-repair smoke test. **Still open:** the complete Ollama/oMLX/MTPLX comparison, Ollama cold-cache isolation, and productive MTP decoding in oMLX.'
            new=f'**Completed:** the [five-configuration matched comparison](results/{SNAPSHOT}/README.md), cold/warm replay, answer evaluation, and a productive MTP norm-convention diagnostic. Historical kernel and metadata-only studies remain separate. The actual-agent integration outcome is recorded in the final report.'
            text=text.replace(old,new)
            if f'results/{SNAPSHOT}/README.md' not in text:text+='\n\n'+new+'\n'
            readme.write_text(text)
            index=SOURCE/'results/README.md';entry=f'\n- [Final five-configuration comparison]({SNAPSHOT}/README.md): post-template isolation, native oMLX AR/MTP, serial MTPLX AR/MTP, installed Ollama default speculation, and answer evaluation.\n'
            if SNAPSHOT not in index.read_text():index.write_text(index.read_text()+entry)
            status.update(status='validated_ready_to_publish',integration_status=json.loads(integration.read_text())['status']);save()
            if publish:
                command(['git','add','--',str(Path('results')/SNAPSHOT),'README.md','results/README.md'],SOURCE)
                paths=command(['git','diff','--cached','--name-only'],SOURCE).splitlines()
                if not paths or any(p not in ['README.md','results/README.md'] and not p.startswith('results/'+SNAPSHOT+'/') for p in paths):raise RuntimeError('Unexpected staged publication paths')
                command(['git','diff','--cached','--check'],SOURCE)
                command(['git','commit','-m','Add completed five-configuration Qwen benchmark results'],SOURCE)
                git_env={**os.environ,'GIT_TERMINAL_PROMPT':'0','GIT_SSH_COMMAND':'ssh -o BatchMode=yes -o ConnectTimeout=10'}
                command(['git','push','origin','HEAD:refs/heads/finish-comparison'],SOURCE,env=git_env)
                command(['git','push','origin','HEAD:refs/heads/main'],SOURCE,env=git_env)
                head=command(['git','rev-parse','HEAD'],SOURCE)
                remote=command(['git','ls-remote','origin','refs/heads/main'],SOURCE,env=git_env).split()[0]
                if remote!=head:raise RuntimeError('Published main SHA changed before verification')
                status.update(status='published',commit=head);save()
                final=update_vault(Path.home()/'Local/Obsidian Vault',snapshot,evidence/'obsidian-backups',status['integration_status']=='complete')
                status.update(status='complete',report_url=URL+'/blob/main/results/'+SNAPSHOT+'/README.md',obsidian_note=str(final));save()
    except BaseException as exc:
        status.update(status='failed',error=type(exc).__name__+': '+str(exc));save();raise
    return status


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--watch',action='store_true');parser.add_argument('--publish',action='store_true')
    args=parser.parse_args();project=args.project.resolve()
    if not args.execute:
        path=project/'postprocessing-status.json';print(path.read_text() if path.exists() else '{"status":"not started"}');return
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.watch:
        save_json(project/'postprocessing-status.json',{'status':'waiting_for_pipeline','pid':os.getpid(),'main_run_id':MAIN,'updated_utc':datetime.now(timezone.utc).isoformat()})
        deadline=time.monotonic()+36*3600
        while True:
            path=project/'pipeline-status.json';state=json.loads(path.read_text()) if path.exists() else {}
            if state.get('status')=='complete':break
            if state.get('status')=='failed':
                save_json(project/'postprocessing-status.json',{'status':'stopped_pipeline_failed','main_run_id':MAIN,'updated_utc':datetime.now(timezone.utc).isoformat()})
                raise RuntimeError('Timing/grading pipeline failed; finalization stopped')
            if time.monotonic()>deadline:
                save_json(project/'postprocessing-status.json',{'status':'stopped_timeout','main_run_id':MAIN,'updated_utc':datetime.now(timezone.utc).isoformat()})
                raise TimeoutError('Pipeline completion deadline')
            time.sleep(30)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=source_hash:raise RuntimeError('Finalizer source changed while waiting; restart explicitly')
    with exclusive_lock(project/'finalization.lock'):print(json.dumps(finish(project,args.publish),indent=2))


if __name__=='__main__':main()
