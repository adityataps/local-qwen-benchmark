"""Queue synthetic MTP compatibility checks after the exact ongoing timing job."""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from .client import save_json
from . import experiment
from .host import MODEL, engine, exclusive_lock, isolated, pid_start
from .mtp_repair import mtp_activity, read_header
from .report import timing_complete
from .workloads import objective_score, performance_tasks, quality_tasks


def prior_ready(project, main_id, warm_id):
    project=Path(project)
    state=json.loads((project/'pipeline-status.json').read_text())
    if state.get('main_run_id')!=main_id or state.get('warm_run_id')!=warm_id:
        raise RuntimeError('Prior pipeline IDs changed; inspect before starting MTP validation')
    if state.get('status') not in ['complete','failed']: return False
    for run_id in [main_id,warm_id]:
        root=project/'runs'/run_id
        if not timing_complete(root): raise RuntimeError('Prior timing did not finish: '+run_id)
        receipts=list(root.glob('restore-*.json'))
        if not receipts: raise RuntimeError('Prior restoration receipt missing: '+run_id)
        for path in receipts:
            receipt=json.loads(path.read_text())
            if not receipt.get('restored') or receipt.get('restore_errors') or receipt.get('config_hashes_changed'):
                raise RuntimeError('Prior service restoration not verified: '+str(path))
    return True


def verify_view(view):
    view=Path(view)
    if view.name!=MODEL: raise ValueError('Unexpected repaired model directory name')
    manifest=json.loads((view/'repair-manifest.json').read_text())
    config_hash=hashlib.sha256((view/'config.json').read_bytes()).hexdigest()
    source=Path(manifest['source'])
    if config_hash!=manifest['repaired_config_sha256'] or hashlib.sha256((source/'config.json').read_bytes()).hexdigest()!=manifest['source_config_sha256']:
        raise RuntimeError('Repair/source config changed after preparation')
    if read_header(view/'mtp.safetensors')[1]!=manifest['mtp_header_sha256']:
        raise RuntimeError('MTP header changed after preparation')
    for name,info in manifest['linked_files'].items():
        path=view/name
        stat=path.stat()
        if not path.is_symlink() or not path.samefile(info['source']) or (stat.st_dev,stat.st_ino,stat.st_size)!=(info['device'],info['inode'],info['size_bytes']):
            raise RuntimeError('Repaired view no longer links the prepared files: '+name)
    return manifest


def smoke_tasks():
    quality=quality_tasks()
    return [t for t in quality if t['id'] in ['math-0','math-1','math-2','json-0','json-1','json-2']]+performance_tasks()[:2]


async def validate(root, view, summary):
    from transformers import AutoTokenizer
    experiment.TOKENIZER=AutoTokenizer.from_pretrained(view,local_files_only=True,trust_remote_code=False)
    tasks=smoke_tasks(); save_json(root/'tasks.json',tasks)
    receipt=root/('restore-'+str(time.time_ns())+'.json')
    answers={}
    with isolated(receipt):
        for mode in ['ar','mtp']:
            with engine('omlx-ar-native',root/('engine-'+mode),omlx_mtp_enabled=mode=='mtp',omlx_model_dir=view.parent) as endpoint:
                warm=[{'id':'warmup','profile':'synthetic','messages':[{'role':'user','content':'Explain latency and throughput in a paragraph.'}],'tools':[],'max_tokens':64}]
                await experiment.measured(root,endpoint,warm,1,'warmup-'+mode)
                for concurrency in [1,2,4]:
                    jobs=[{'id':task['id'],'task_id':task['id'],'profile':'synthetic','messages':[{'role':'system','content':'Answer the synthetic user task directly. Do not call tools.'},{'role':'user','content':task['prompt']}],'tools':[],'max_tokens':128} for task in tasks]
                    jobs=experiment.isolate_jobs(jobs,9000+concurrency)
                    name=mode+'-c'+str(concurrency)
                    trial=await experiment.measured(root,endpoint,jobs,concurrency,name)
                    activity=mtp_activity((root/name/'server-log-excerpt.txt').read_text())
                    scores=[objective_score(task,row['text']) for task,row in zip(tasks,trial['requests'])]
                    checks=[score for score in scores if score['applicable']]
                    row={'mode':mode,'concurrency':concurrency,'successful':trial['successful_requests'],'requested':len(tasks),'objective_passed':sum(score['passed'] for score in checks),'objective_total':len(checks),'drafted':sum(item['drafted'] for item in activity),'accepted':sum(item['accepted'] for item in activity),'mtp_log_summaries':activity,'makespan_s':trial['makespan_s'],'aggregate_tok_s':trial['aggregate_tok_s']}
                    row['mtp_activity_observed']=row['drafted']>0
                    summary['conditions'].append(row)
                    for result in trial['requests']: answers[(mode,concurrency,result['id'])]=result['text']
                    save_json(root/'partial-summary.json',summary)
                    if row['objective_passed']!=row['objective_total']: raise RuntimeError('Reference answer check failed: '+name)
                    if mode=='mtp' and concurrency==1 and not row['mtp_activity_observed']:
                        raise RuntimeError('MTP loaded but no actual drafting counters were found at concurrency 1')
    restored=json.loads(receipt.read_text())
    if not restored.get('restored') or restored.get('restore_errors') or restored.get('config_hashes_changed'):
        raise RuntimeError('Validation service restoration not verified')
    summary['restoration_verified']=True
    summary['exact_agreement']={str(c):{'matching':sum(answers[('ar',c,t['id'])]==answers[('mtp',c,t['id'])] for t in tasks),'total':len(tasks)} for c in [1,2,4]}


def write_report(project, state, summary):
    lines=['# oMLX MTP metadata repair validation','',f'**Status: {state["status"]}.**','',
        'The repaired view adds six quantization overrides and links the unchanged source tensor files. AR and MTP use the same repaired view and native-kernel environment. These are short synthetic compatibility checks, separate from the full serving benchmark.','',
        '| Mode | Concurrency | Requests | Objective checks | Drafted | Accepted | MTP activity observed |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in summary['conditions']:
        lines.append(f'| {row["mode"]} | {row["concurrency"]} | {row["successful"]}/{row["requested"]} | {row["objective_passed"]}/{row["objective_total"]} | {row["drafted"]} | {row["accepted"]} | {row["mtp_activity_observed"]} |')
    for c,agreement in summary.get('exact_agreement',{}).items():
        lines.append(f'\nConcurrency {c}: {agreement["matching"]}/{agreement["total"]} AR/MTP outputs match exactly. Agreement is separate from correctness.')
    if state.get('error'): lines+=['','Error: '+state['error']]
    lines+=['','Kernel/model load success alone does not establish speculative activity. Higher-concurrency fallback, when no draft counters are present, remains explicit. Open-ended performance prompts are not correctness-scored and use a 128-token cap. Raw streams, token/cache audits, settings, MTP logs and restoration receipts are retained. No cloud judge or paid API calls were made.','']
    (Path(project)/'VALIDATION_REPORT.md').write_text('\n'.join(lines))


def run(project, prior_project, main_id, warm_id, view, wait_timeout=86400):
    project=Path(project).resolve(); prior_project=Path(prior_project).resolve(); view=Path(view).resolve()
    with exclusive_lock(project/'validation.lock'):
        run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-mtp-repair'
        root=project/'runs'/run_id; root.mkdir(parents=True,exist_ok=False)
        state={'status':'waiting_for_benchmark','pid':os.getpid(),'run_id':run_id,'prior_main_id':main_id,'prior_warm_id':warm_id,'view':str(view)}
        summary={'conditions':[],'restoration_verified':False}
        path=project/'validation-status.json'
        try:
            repair=verify_view(view); save_json(root/'repair-manifest.json',repair)
            sources={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (project/'qwen_bench').glob('*.py')}
            save_json(root/'source-sha256.json',sources)
            prior=json.loads((prior_project/'pipeline-status.json').read_text())
            prior_pid=prior.get('pid'); prior_start=pid_start(prior_pid) if prior_pid else None
            deadline=time.monotonic()+wait_timeout
            while True:
                state['updated_utc']=datetime.now(timezone.utc).isoformat(); save_json(path,state)
                ready=prior_ready(prior_project,main_id,warm_id)
                alive=prior_start is not None and pid_start(prior_pid)==prior_start
                if ready and not alive: break
                if time.monotonic()>deadline: raise TimeoutError('Prior benchmark wait deadline; no new model was loaded')
                time.sleep(30)
            verify_view(view)
            state['status']='validating'; save_json(path,state)
            asyncio.run(validate(root,view,summary))
            state['status']='complete'
        except BaseException as exc:
            state.update(status='failed',error=type(exc).__name__+': '+str(exc))
            raise
        finally:
            state['updated_utc']=datetime.now(timezone.utc).isoformat()
            save_json(path,state); save_json(root/'summary.json',summary)
            write_report(project,state,summary)
    return state


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path.cwd())
    parser.add_argument('--prior-project',type=Path,required=True)
    parser.add_argument('--prior-main',required=True)
    parser.add_argument('--prior-warm',required=True)
    parser.add_argument('--view',type=Path,required=True)
    args=parser.parse_args()
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(SystemExit('Validation terminated')))
    run(args.project,args.prior_project,args.prior_main,args.prior_warm,args.view)


if __name__=='__main__': main()
