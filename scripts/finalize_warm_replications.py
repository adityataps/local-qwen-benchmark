"""Validate, report and publish the separately collected warm/agent follow-up."""
from datetime import datetime,timezone
import json,os,re,shutil,subprocess,sys,time
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
from qwen_bench.host import exclusive_lock
from qwen_bench.report import append_obsidian_report
from scripts.build_warm_report import build,SNAPSHOT,FILES
from scripts.export_warm_replications import export_runs,RUN_IDS
from scripts.check_agent_integration import verify_saved_integration
from scripts.finalize_followup import (POST,supporting_note,REMOTE,URL,checkpoint,digest_file,dirty_paths,git_blob,
    command,allowed_paths,verify_generated,snapshot_paths,commit_artifacts,publish_commit,edit_note)

BRANCH='warm-replication-agent-fix'
PROBE='20261124-actual-agent-integration-rerun'
NOTE='Qwen benchmark - Warm replications and agent validation'


def require_collection(project):
    state=json.loads((project/'replication-status.json').read_text())
    expected=[('agent-integration',PROBE),('warm-repeat-1',RUN_IDS[1]),('warm-repeat-2',RUN_IDS[2])]
    if (state.get('status')!='collected' or state.get('integration_run_id')!=PROBE
            or state.get('warm_run_ids')!=list(RUN_IDS[1:])
            or [(r.get('stage'),r.get('run_id')) for r in state.get('stages',[])]!=expected
            or any(r.get('status')!='complete' for r in state['stages'])):
        raise RuntimeError('Expected successful agent probe and both completed warm notebooks')
    return state


def update_vault(vault,snapshot,backup):
    vault=Path(vault);snapshot=Path(snapshot);backup=Path(backup)
    folder=vault/'Personal/Blog'/POST
    if not (folder/(POST+'.md')).is_file():raise RuntimeError('Expected the existing per-post Obsidian folder')
    backup.mkdir(parents=True,exist_ok=True,mode=0o700)
    image=snapshot/'throughput.png';attachments=vault/'Attachments';attachments.mkdir(exist_ok=True)
    name='Qwen benchmark 2026-11-24 - warm-replication.png';destination=attachments/name
    if destination.exists() and digest_file(destination)!=digest_file(image):
        name='Qwen benchmark 2026-11-24 - warm-replication-'+digest_file(image)[:8]+'.png';destination=attachments/name
    if not destination.exists():shutil.copy2(image,destination)
    report=re.sub(r'!\[[^\]]*\]\(throughput\.png\)',lambda _:'![[%s]]'%name,(snapshot/'README.md').read_text())
    report=report.replace('(../2026-11-24-final-comparison/README.md)',f'({URL}/blob/main/results/2026-11-24-final-comparison/README.md)')
    converted=backup/'followup-report.md';converted.write_text(report)
    final=supporting_note(folder,NOTE);final.parent.mkdir(parents=True,exist_ok=True)
    if not final.exists():
        day=datetime.now().astimezone().date().isoformat()
        with final.open('x') as f:f.write(f"---\ncreated: '{day}'\nmodified: '{day}'\ntags:\n  - blog\n  - llm\n  - benchmarks\nstatus: validated\ntype: experiment-results\n---\n\n# {NOTE}\n\nPost: [[{POST}]] · [Private repository]({URL})\n")
    append_obsidian_report(final,converted,'warm-replication-20261124',backup/'followup-note-before-export.md')
    marker='<!-- warm-followup: 20261124 -->'
    for filename in [POST,'Qwen benchmark - Experiment results','Qwen benchmark - Research','Qwen benchmark - Remaining tests']:
        path=folder/(filename+'.md') if filename==POST else supporting_note(folder,filename)
        if path.exists():
            edit_note(path,lambda text:text if marker in text else text+'\n\n## Warm replication and actual-agent follow-up\n\n'+marker+'\n\n[['+NOTE+']] records three cache-enabled repetitions and the successful restricted Hermes/OpenClaw file-tool rerun. The original single-run and failed-probe observations remain historical evidence; broader toolsets and GUI deployment are separate extensions.\n',backup)
    return final


def prepare(project,state,status_path):
    snapshot=SOURCE/'results'/SNAPSHOT
    with TemporaryDirectory(prefix='.warm-finalization-',dir=project/'runs'/RUN_IDS[2]) as temporary:
        expected=Path(temporary)/'snapshot'
        export_runs([project/'runs'/name for name in RUN_IDS],expected,project/'runs'/PROBE/'summary.json');build(expected)
        paths=snapshot_paths(expected,FILES)
        base={name:git_blob(SOURCE,state['source_commit'],name) for name in ['README.md','results/README.md']}
        entry=f'\n- [Warm replication and actual-agent validation]({SNAPSHOT}/README.md): three matched cache-enabled runs and the separately repaired read-only agent probe.\n'
        docs={'README.md':base['README.md']+f'\n\nLatest follow-up: [three warm repetitions and successful actual-agent validation](results/{SNAPSHOT}/README.md). Original measurements and quality judgments are preserved.\n'.encode(),
              'results/README.md':base['results/README.md']+entry.encode()}
        hashes={str(Path('results')/SNAPSHOT/p.name):digest_file(p) for p in paths}
        import hashlib
        hashes.update({name:hashlib.sha256(value).hexdigest() for name,value in docs.items()})
        if state.get('generated_files') and state['generated_files']!=hashes:raise RuntimeError('Follow-up artifact identity changed')
        if snapshot.exists():
            for p in snapshot.iterdir():
                if p.name not in FILES or not p.is_file() or p.is_symlink():raise RuntimeError('Unexpected existing follow-up file')
        for p in paths:
            if p.suffix in ['.json','.md'] and re.search(r'/Users/|/private/|sk-ant-|Bearer ',p.read_text()):raise RuntimeError('Private data in public follow-up')
        checkpoint(status_path,state,generated_files=hashes,status='artifacts_verified')
        snapshot.mkdir(parents=True,exist_ok=True)
        for p in paths:
            target=snapshot/p.name
            if target.exists():
                if digest_file(target)!=hashes[str(Path('results')/SNAPSHOT/p.name)]:raise RuntimeError('Existing follow-up differs')
            else:shutil.copy2(p,target)
        for name,value in docs.items():
            target=SOURCE/name
            if target.read_bytes() not in [base[name],value]:raise RuntimeError('Unrelated README edit')
            target.write_bytes(value)
    verify_generated(SOURCE,state,SNAPSHOT,FILES);return snapshot


def finish(project,publish=False):
    import nbformat
    from nbclient import NotebookClient
    require_collection(project)
    if command(['git','remote','get-url','origin'],SOURCE)!=REMOTE or command(['git','branch','--show-current'],SOURCE)!=BRANCH:
        raise RuntimeError('Unexpected follow-up publishing checkout')
    status_path=project/'replication-postprocessing-status.json'
    state=json.loads(status_path.read_text()) if status_path.exists() else {}
    identity=digest_file(project/'replication-status.json')
    if not state.get('source_commit'):
        if dirty_paths(SOURCE):raise RuntimeError('Pre-existing publishing edits')
        state={'source_commit':command(['git','rev-parse','HEAD'],SOURCE),'collection_sha256':identity,'pid':os.getpid()}
        checkpoint(status_path,state,status='postprocessing')
    if state.get('collection_sha256')!=identity:raise RuntimeError('Completed collection changed')
    head=command(['git','rev-parse','HEAD'],SOURCE)
    if head not in [state['source_commit'],state.get('result_commit')]:
        # A result commit can finish immediately before its checkpoint is persisted.
        changed=set(command(['git','diff','--name-only',state['source_commit'],head],SOURCE).splitlines())
        if (state.get('result_commit') or command(['git','rev-parse','HEAD^'],SOURCE)!=state['source_commit']
                or not changed<=allowed_paths(SNAPSHOT,FILES)):
            raise RuntimeError('Publishing source changed')
    if dirty_paths(SOURCE)-allowed_paths(SNAPSHOT,FILES):raise RuntimeError('Unrelated publishing edits')
    try:
        with exclusive_lock(project/'pipeline.lock'):
            probe=verify_saved_integration(project,project/'runs'/PROBE/'summary.json')
            if probe['status']!='complete':raise RuntimeError('Actual-agent rerun is incomplete')
            snapshot=prepare(project,state,status_path)
            if not state.get('validation_complete'):
                notebook=nbformat.read(SOURCE/'notebooks/WarmReplication.ipynb',as_version=4);nbformat.validate(notebook)
                if any(c.get('outputs') or c.get('execution_count') is not None for c in notebook.cells if c.cell_type=='code'):raise RuntimeError('Source notebook contains executed outputs')
                NotebookClient(notebook,timeout=180,kernel_name='qwen-benchmark',resources={'metadata':{'path':str(SOURCE)}}).execute()
                nbformat.write(notebook,project/'runs'/RUN_IDS[2]/'WarmReplication-executed.ipynb')
                command([sys.executable,'-m','unittest','discover','-s','tests'],SOURCE,timeout=180)
                checkpoint(status_path,state,validation_complete=True,status='validated_ready_to_publish')
            if publish:
                commit_artifacts(SOURCE,state,status_path,SNAPSHOT,FILES)
                publish_commit(SOURCE,state,status_path,branch=BRANCH)
                note=update_vault(Path.home()/'Local/Obsidian Vault',snapshot,project/'runs'/RUN_IDS[2]/'obsidian-backups')
                checkpoint(status_path,state,status='complete',integration_status='complete',report_url=URL+'/blob/main/results/'+SNAPSHOT+'/README.md',obsidian_note=str(note))
    except BaseException as exc:
        checkpoint(status_path,state,status='failed',error=type(exc).__name__+': '+str(exc));raise
    return state


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--watch',action='store_true');parser.add_argument('--publish',action='store_true')
    args=parser.parse_args();project=args.project.resolve();path=project/'replication-postprocessing-status.json'
    if not args.execute:print(path.read_text() if path.exists() else '{"status":"not started"}');return
    source_hash=digest_file(Path(__file__));commit=command(['git','rev-parse','HEAD'],SOURCE)
    with exclusive_lock(project/'replication-finalization.lock'):
        if args.watch:
            state=json.loads(path.read_text()) if path.exists() else {};checkpoint(path,state,status='waiting_for_collection',pid=os.getpid())
            deadline=time.monotonic()+36*3600
            while True:
                collection=json.loads((project/'replication-status.json').read_text())
                if collection.get('status')=='collected':break
                if collection.get('status')=='failed' or time.monotonic()>deadline:
                    checkpoint(path,state,status='stopped_collection_failed',error=collection.get('error','Collection deadline'));return
                time.sleep(30)
        if digest_file(Path(__file__))!=source_hash or command(['git','rev-parse','HEAD'],SOURCE)!=commit:raise RuntimeError('Follow-up source changed while waiting')
        print(json.dumps(finish(project,args.publish),indent=2))


if __name__=='__main__':main()
