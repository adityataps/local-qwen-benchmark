"""Queue synthetic MTP compatibility checks after the exact ongoing timing job."""
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import time

from .client import save_json
from . import experiment
from .host import MODEL, engine, exclusive_lock, isolated, pid_start, verified_restoration
from .mtp_repair import mtp_activity, read_header
from .workloads import objective_score, performance_tasks, quality_tasks


def prior_ready(project, main_id, warm_id):
    project=Path(project)
    state=json.loads((project/'pipeline-status.json').read_text())
    if state.get('main_run_id')!=main_id or state.get('warm_run_id')!=warm_id:
        raise RuntimeError('Prior pipeline IDs changed; inspect before starting MTP validation')
    if state.get('status') not in ['complete','failed']: return False
    for run_id in [main_id,warm_id]:
        root=project/'runs'/run_id
        stage='main' if run_id==main_id else 'warm'
        entries=[e for e in state.get('stages',[]) if e.get('stage')==stage and e.get('run_id')==run_id]
        if len(entries)!=1 or entries[0].get('status')!='complete' or type(entries[0].get('exit_code')) is not int or entries[0]['exit_code']!=0:
            raise RuntimeError('Prior timing stage did not complete successfully: '+run_id)
        entry=entries[0]
        try:
            start=datetime.fromisoformat(entry['started_utc']); end=datetime.fromisoformat(entry['finished_utc'])
            events=[json.loads(line) for line in (root/'progress.jsonl').read_text().splitlines() if line.strip()]
            events=[e for e in events if start<=datetime.fromisoformat(e['utc'])<=end]
        except (KeyError,ValueError,TypeError) as exc:
            raise RuntimeError('Malformed timing attempt metadata: '+run_id) from exc
        attempts=[i for i,e in enumerate(events) if e.get('event')=='experiment_start' and e.get('stage')==stage]
        if not attempts: raise RuntimeError('No timing attempt matches the completed stage: '+run_id)
        attempt=attempts[-1]; tail=events[attempt+1:]
        completed=[i for i,e in enumerate(tail) if e.get('event')=='timing_complete']
        restored=[i for i,e in enumerate(tail) if e.get('event')=='services_restored']
        if not completed or not restored or restored[-1]<=completed[-1]: raise RuntimeError('Timing/restoration markers missing for this attempt: '+run_id)
        receipt_path=Path(events[attempt]['receipt']).resolve()
        if receipt_path.parent!=root.resolve() or not receipt_path.name.startswith('restore-'):
            raise RuntimeError('Unexpected timing receipt path')
        receipt=json.loads(receipt_path.read_text())
        if receipt.get('restored') is not True or receipt.get('restore_errors')!=[] or receipt.get('config_hashes_changed')!=[]:
            raise RuntimeError('Prior service restoration not verified: '+str(receipt_path))
    return True


@contextmanager
def prior_slot(project, main_id, warm_id):
    with exclusive_lock(Path(project)/'pipeline.lock'):
        if not prior_ready(project,main_id,warm_id): raise RuntimeError('Prior pipeline changed before validation')
        yield


def verify_view(view, approval):
    view=Path(view)
    if view.name!=MODEL: raise ValueError('Unexpected repaired model directory name')
    manifest=json.loads((view/'repair-manifest.json').read_text())
    if manifest!=approval: raise RuntimeError('View manifest changed from the independently pinned approval')
    config_hash=hashlib.sha256((view/'config.json').read_bytes()).hexdigest()
    source=Path(manifest['source'])
    names=set(manifest['linked_files'])
    actual_source={p.name for p in source.iterdir() if p.name not in ['config.json','repair-manifest.json'] and not p.name.startswith('.')}
    if actual_source!=names or {p.name for p in view.iterdir()}!=names|{'config.json','repair-manifest.json'}:
        raise RuntimeError('Model view/source file inventory changed')
    if config_hash!=manifest['repaired_config_sha256'] or hashlib.sha256((source/'config.json').read_bytes()).hexdigest()!=manifest['source_config_sha256']:
        raise RuntimeError('Repair/source config changed after preparation')
    if read_header(view/'mtp.safetensors')[1]!=manifest['mtp_header_sha256']:
        raise RuntimeError('MTP header changed after preparation')
    for name,info in manifest['linked_files'].items():
        path=view/name
        stat=path.stat()
        if not path.is_symlink() or not path.samefile(source/name) or not path.samefile(info['source']) or (stat.st_dev,stat.st_ino,stat.st_size)!=(info['device'],info['inode'],info['size_bytes']):
            raise RuntimeError('Repaired view no longer links the prepared files: '+name)
    return manifest


def validate_condition(row):
    if row['objective_passed']!=row['objective_total']: raise RuntimeError('Reference answer check failed')
    if row['mode']=='ar' and row['drafted']>0: raise RuntimeError('Drafting observed in the AR control')
    if row['mode']=='mtp' and row['concurrency']==1 and row['drafted']==0:
        raise RuntimeError('MTP loaded but no actual drafting counters were found at concurrency 1')
    if row.get('require_positive_acceptance') and row['mode']=='mtp' and row['concurrency']==1:
        if row.get('accepted',0)<=0 or row.get('draft_emits',0)<=0:
            raise RuntimeError('MTP acceleration gate failed: require accepted and emitted draft tokens')


@contextmanager
def diagnostic_logging():
    previous=os.environ.get('BENCH_OMLX_LOG_LEVEL')
    os.environ['BENCH_OMLX_LOG_LEVEL']='debug'
    try: yield
    finally:
        if previous is None: os.environ.pop('BENCH_OMLX_LOG_LEVEL',None)
        else: os.environ['BENCH_OMLX_LOG_LEVEL']=previous


def verify_norm_diagnostic(root, approval):
    """Require successful matched smoke evidence for this exact prepared overlay."""
    from .report import load_trials
    root=Path(root).resolve(); summary_path=root/'summary.json'
    summary=json.loads(summary_path.read_text())
    if json.loads((root/'overlay-approval.json').read_text())!=approval:
        raise RuntimeError('Acceptance diagnostic belongs to a different overlay')
    receipt=Path(summary['restoration_receipt']).resolve()
    if summary.get('restoration_verified') is not True or receipt.parent!=root or not verified_restoration(json.loads(receipt.read_text())):
        raise RuntimeError('Acceptance diagnostic restoration/config integrity is unverified')
    conditions=summary.get('conditions',[])
    expected={(m,c) for m in ['ar','mtp'] for c in [1,2,4]}
    if len(conditions)!=6 or {(r['mode'],r['concurrency']) for r in conditions}!=expected:
        raise RuntimeError('Acceptance diagnostic matrix is incomplete')
    trials={t['condition']:t for t in load_trials(root)}
    for row in conditions:
        trial=trials.get(f'{row["mode"]}-c{row["concurrency"]}',{})
        if not trial.get('validated') or trial.get('requested_requests')!=row['requested'] or trial.get('successful_requests')!=row['requested']:
            raise RuntimeError('Acceptance diagnostic has an invalid trial checkpoint')
        if row['requested']<8 or row['successful']!=row['requested'] or row['objective_total']<6 or row['objective_passed']!=row['objective_total']:
            raise RuntimeError('Acceptance diagnostic requests/correctness checks failed')
        validate_condition({**row,'require_positive_acceptance':True})
    return {'run_id':root.name,'summary_sha256':hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            'approval_sha256':hashlib.sha256((root/'overlay-approval.json').read_bytes()).hexdigest(),
            'restoration_sha256':hashlib.sha256(receipt.read_bytes()).hexdigest()}


def mtp_log_evidence(log_text):
    """Retain every stats segment; explicit multirow cycles prove batching activity."""
    segments=[]; cycles=[]; activations=[]; parked=[]
    pattern=r'MTP\[([^\]]+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+).*?accept=(\d+)/(\d+)'
    for number,line in enumerate(log_text.splitlines(),1):
        match=re.search(pattern,line)
        if match:
            uid,finish,tokens,count,accepted,examined=match.groups()
            emitted=re.search(r'emits\[init=(\d+),draft=(\d+),bonus=(\d+),verify=(\d+)\]',line)
            segments.append({'line':number,'uid':uid,'finish':finish,'tokens':int(tokens),'cycles':int(count),
                             'accepted':int(accepted),'examined_draft_positions':int(examined),
                             'draft_emits':int(emitted.group(2)) if emitted else 0})
        match=re.search(r'Lightning MTP batch cost: rows=(\d+) depth=(\d+) accepts=(\[[\d, ]*\])',line)
        if match:
            rows,depth,counts=match.groups()
            cycles.append({'line':number,'rows':int(rows),'depth':int(depth),'accepted_by_row':json.loads(counts)})
        match=re.search(r'Lightning MTP batch activated for (\d+) sequences',line)
        if match: activations.append({'line':number,'rows':int(match.group(1))})
        if 'Lightning MTP batch parked:' in line: parked.append(number)
    return {'segments':segments,'multirow_activations':activations,'parked_at_lines':parked,
            'multirow_verify_observations':cycles,
            'multirow_acceptance_observed':any(c['rows']>1 and any(a>0 for a in c['accepted_by_row']) for c in cycles)}


def record_restoration(receipt, summary):
    if not Path(receipt).exists():
        summary['restoration_verified']=False
        return
    value=json.loads(Path(receipt).read_text())
    summary['restoration_verified']=value.get('restored') is True and value.get('restore_errors')==[] and value.get('config_hashes_changed')==[]
    summary['restoration_receipt']=str(receipt)


def smoke_tasks():
    quality=quality_tasks()
    return [t for t in quality if t['id'] in ['math-0','math-1','math-2','json-0','json-1','json-2']]+performance_tasks()[:2]


async def validate(root, view, summary, require_acceptance=False):
    from transformers import AutoTokenizer
    experiment.TOKENIZER=AutoTokenizer.from_pretrained(view,local_files_only=True,trust_remote_code=False)
    tasks=smoke_tasks(); save_json(root/'tasks.json',tasks)
    receipt=root/('restore-'+str(time.time_ns())+'.json')
    answers={}
    try:
        with isolated(receipt):
            for mode in ['ar','mtp']:
                label='omlx-mtp-native' if require_acceptance and mode=='mtp' else 'omlx-ar-native'
                with engine(label,root/('engine-'+mode),omlx_mtp_enabled=mode=='mtp',omlx_model_dir=view.parent) as endpoint:
                    warm=[{'id':'warmup','profile':'synthetic','messages':[{'role':'user','content':'Explain latency and throughput in a paragraph.'}],'tools':[],'max_tokens':64}]
                    await experiment.measured(root,endpoint,warm,1,'warmup-'+mode)
                    for concurrency in [1,2,4]:
                        jobs=[{'id':task['id'],'task_id':task['id'],'profile':'synthetic','messages':[{'role':'system','content':'Answer the synthetic user task directly. Do not call tools.'},{'role':'user','content':task['prompt']}],'tools':[],'max_tokens':256 if require_acceptance and task['kind']=='performance' else 128} for task in tasks]
                        jobs=experiment.isolate_jobs(jobs,9000+concurrency)
                        name=mode+'-c'+str(concurrency)
                        trial=await experiment.measured(root,endpoint,jobs,concurrency,name)
                        activity=mtp_activity((root/name/'server-log-excerpt.txt').read_text())
                        scores=[objective_score(task,row['text']) for task,row in zip(tasks,trial['requests'])]
                        checks=[score for score in scores if score['applicable']]
                        row={'mode':mode,'concurrency':concurrency,'successful':trial['successful_requests'],'requested':len(tasks),'objective_passed':sum(score['passed'] for score in checks),'objective_total':len(checks),'drafted':sum(item['drafted'] for item in activity),'accepted':sum(item['accepted'] for item in activity),'mtp_log_summaries':activity,'makespan_s':trial['makespan_s'],'aggregate_tok_s':trial['aggregate_tok_s']}
                        if require_acceptance:
                            evidence=mtp_log_evidence((root/name/'server-log-excerpt.txt').read_text())
                            row.update(require_positive_acceptance=True,segment_evidence=evidence,
                                       drafted=sum(s['examined_draft_positions'] for s in evidence['segments']),
                                       accepted=sum(s['accepted'] for s in evidence['segments']),
                                       draft_emits=sum(s['draft_emits'] for s in evidence['segments']))
                        row['mtp_counters_observed']=row['drafted']>0
                        summary['conditions'].append(row)
                        for result in trial['requests']: answers[(mode,concurrency,result['id'])]=result['text']
                        save_json(root/'partial-summary.json',summary)
                        validate_condition(row)
    finally:
        record_restoration(receipt,summary)
    if summary['restoration_verified'] is not True: raise RuntimeError('Validation service restoration not verified')
    summary['exact_agreement']={str(c):{'matching':sum(answers[('ar',c,t['id'])]==answers[('mtp',c,t['id'])] for t in tasks),'total':len(tasks)} for c in [1,2,4]}


def write_report(project, state, summary):
    title='oMLX MTP norm-overlay validation' if summary.get('require_positive_acceptance') else 'oMLX MTP metadata repair validation'
    lines=['# '+title,'',f'**Status: {state["status"]}.**','',
        'These are short synthetic compatibility checks, separate from the full serving benchmark. A prepared or verified view alone does not establish successful model loading or generation.','',
        '| Mode | Concurrency | Requests | Objective checks | Drafted | Accepted | Draft counters observed in workload |',
        '|---|---:|---:|---:|---:|---:|---|']
    for row in summary['conditions']:
        lines.append(f'| {row["mode"]} | {row["concurrency"]} | {row["successful"]}/{row["requested"]} | {row["objective_passed"]}/{row["objective_total"]} | {row["drafted"]} | {row["accepted"]} | {row["mtp_counters_observed"]} |')
    if not summary['conditions']: lines+=['','No completed measured conditions.']
    lines+=['',f'Restoration verified: {summary.get("restoration_verified",False)}']
    for c,agreement in summary.get('exact_agreement',{}).items():
        lines.append(f'\nConcurrency {c}: {agreement["matching"]}/{agreement["total"]} AR/MTP outputs match exactly. Agreement is separate from correctness.')
    if state.get('error'): lines+=['','Error: '+state['error']]
    cap=256 if summary.get('require_positive_acceptance') else 128
    lines+=['',f'Kernel/model load success alone does not establish speculative activity. Counters during a concurrency-2/4 workload do not prove simultaneous MTP decoding; absent counters alone do not establish fallback. Open-ended performance prompts are not correctness-scored and use a {cap}-token cap. Evidence for any attempted requests and cleanup is retained in the run directory. No cloud judge or paid API calls were made.','']
    if summary.get('require_positive_acceptance'):
        lines+=['For this norm-overlay diagnostic, the draft column sums examined draft positions from disjoint log segments, not every deeper proposed token. Performance probes use a 256-token cap. C1 requires accepted drafts and positive draft emits before C2/C4.','',
                '| Mode | Concurrency | Draft emits (head or context copy) | Explicit multirow head acceptance observed |',
                '|---|---:|---:|---|']
        for row in summary['conditions']:
            lines.append(f'| {row["mode"]} | {row["concurrency"]} | {row.get("draft_emits",0)} | {row.get("segment_evidence",{}).get("multirow_acceptance_observed",False)} |')
    (Path(project)/'VALIDATION_REPORT.md').write_text('\n'.join(lines))


async def run_norm_diagnostic(project, manifest_path, run_id=None):
    """Notebook entry point for the explicitly prepared, acceptance-gated overlay."""
    from .mtp_norm_overlay import verify_overlay
    project=Path(project).resolve(); manifest_path=Path(manifest_path).resolve()
    run_id=run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-mtp-norm-diagnostic'
    root=project/'runs'/run_id; root.mkdir(parents=True,exist_ok=False)
    state={'status':'running','run_id':run_id,'pid':os.getpid()}
    summary={'conditions':[],'restoration_verified':False,'require_positive_acceptance':True}
    try:
        with exclusive_lock(project/'pipeline.lock'),diagnostic_logging():
            approval=verify_overlay(manifest_path)
            view=Path(os.environ['BENCH_OMLX_NATIVE_MODEL_DIR'])/MODEL
            runtime=Path(os.environ['BENCH_OMLX_NATIVE_VENV'])
            if not view.is_dir() or view.resolve()!=Path(approval['model_view']).resolve() or runtime.resolve()!=Path(approval['overlay']).resolve():
                raise ValueError('Diagnostic runtime/model view differs from the verified overlay')
            save_json(root/'overlay-approval.json',approval)
            save_json(root/'source-sha256.json',{str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (project/'qwen_bench').glob('*.py')})
            experiment.provenance(root,['omlx-ar-native','omlx-mtp-native'])
            save_json(project/'norm-diagnostic-status.json',state)
            await validate(root,view,summary,require_acceptance=True)
            experiment.emit(root,'timing_complete')
            experiment.emit(root,'services_restored')
            state['status']='complete'
    except BaseException as exc:
        state.update(status='failed',error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        state['updated_utc']=datetime.now(timezone.utc).isoformat()
        save_json(project/'norm-diagnostic-status.json',state); save_json(root/'summary.json',summary)
        write_report(project,state,summary)
    return str(root)


def run(project, prior_project, main_id, warm_id, view, wait_timeout=86400):
    project=Path(project).resolve(); prior_project=Path(prior_project).resolve(); view=Path(view).resolve()
    with exclusive_lock(project/'validation.lock'):
        run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-mtp-repair'
        root=project/'runs'/run_id; root.mkdir(parents=True,exist_ok=False)
        state={'status':'waiting_for_benchmark','pid':os.getpid(),'run_id':run_id,'prior_main_id':main_id,'prior_warm_id':warm_id,'view':str(view)}
        summary={'conditions':[],'restoration_verified':False}
        path=project/'validation-status.json'
        try:
            approval=json.loads((project/'private/repair-location.json').read_text())['manifest']
            repair=verify_view(view,approval); save_json(root/'approved-repair-manifest.json',approval)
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
            with prior_slot(prior_project,main_id,warm_id):
                verify_view(view,approval)
                if any(hashlib.sha256((project/name).read_bytes()).hexdigest()!=digest for name,digest in sources.items()):
                    raise RuntimeError('Validation source changed while waiting')
                summary['view_verified']=True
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
