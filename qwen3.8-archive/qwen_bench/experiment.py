"""Counterbalanced experiments and append-only condition checkpoints."""

import asyncio
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import hashlib
import sys
import os

from .client import run_trial, save_json
from .host import engine, isolated, json_http, memory_sample, command, TRIAL, MODEL, omlx_venv
from .workloads import build_jobs, digest, performance_tasks, quality_tasks, render_jobs

ENGINES=['omlx-ar','mtplx-mtp','mtplx-ar','ollama-ar']
KNOWN_ENGINES=ENGINES+['omlx-ar-native','omlx-mtp-native']
TOKENIZER=None


def resolve_engines(selected=None):
    if selected is None:
        selected=os.environ['BENCH_ENGINES'].split(',') if 'BENCH_ENGINES' in os.environ else ENGINES
    labels=[label.strip() for label in selected]
    if not labels or len(labels)!=len(set(labels)) or any(label not in KNOWN_ENGINES for label in labels):
        raise ValueError('Select distinct known benchmark engines: '+', '.join(KNOWN_ENGINES))
    return labels


def isolate_jobs(jobs, variant):
    out=copy.deepcopy(jobs)
    for i,j in enumerate(out):
        # Insert after rendering: this model's template puts tools before system content.
        j['cache_isolation_nonce']=digest({'variant':variant,'position':i})
        if not j['messages'] or j['messages'][0]['role']!='system':
            j['messages'].insert(0,{'role':'system','content':''})
        j['request_sha256']=digest(j)
    return out


def quality_conditions(envelopes, tasks):
    jobs=[]
    for task in tasks:
        for profile in ['hermes','openclaw']:
            j=build_jobs({n:envelopes[profile] for n in ['hermes','openclaw']},[task],1)[0]
            j['profile']=profile; j['id']=profile+'-'+task['id']; jobs.append(j)
    full=isolate_jobs(jobs,700)
    subset=[copy.deepcopy(j) for j in full if j['task_id'] in ['math-0','json-0','judge-2','judge-6']]
    return {1:full,4:subset}


def pin_inputs(path, value):
    path=Path(path)
    if path.exists():
        if digest(json.loads(path.read_text()))!=digest(value):
            raise ValueError('Frozen run inputs changed; use a new run ID: '+str(path))
    else: save_json(path,value)


def load_completed(path, input_sha256):
    path=Path(path)
    marker=path/'complete.json'
    trial=path/'trial.json'
    if not marker.exists() or not trial.exists(): return None
    commit=json.loads(marker.read_text())
    if commit.get('input_sha256')!=input_sha256: raise ValueError('Completed condition inputs changed')
    value=json.loads(trial.read_text())
    if digest(value)!=commit.get('trial_sha256'): return None
    return value


def cache_evidence(rows, log_text):
    import re
    counts=[r['usage'].get('prompt_tokens_details',{}).get('cached_tokens') for r in rows]
    origin='response_usage'
    if not all(isinstance(n,int) for n in counts):
        logged=[int(n) for n in re.findall(r'\bcached=(\d+)',log_text)]
        if len(logged)==len(rows): counts=logged; origin='Ollama prefix-cache log'
    if counts and all(isinstance(n,int) for n in counts):
        observed='cold' if max(counts)==0 else ('header_only' if max(counts)<=4 else 'reused')
    else: observed='unverified'
    return {'observed':observed,'counts':counts,'source':origin}


def emit(root, name, **fields):
    event={'event':name,'utc':datetime.now(timezone.utc).isoformat(),**fields}
    line=json.dumps(event)
    print(line,flush=True)
    with (root/'progress.jsonl').open('a') as f: f.write(line+'\n')


def provenance(root, labels=None):
    from importlib import metadata
    info={'hardware':command(['/usr/sbin/system_profiler','SPHardwareDataType']).stdout,
          'os':command(['/usr/bin/sw_vers']).stdout,'python':sys.version,'python_executable':sys.executable,
          'engines':{},'weight_comparison':'oMLX and MTPLX share tensor payloads; Ollama uses its existing mixed NVFP4/MXFP8 package and is a practical configuration comparison.'}
    runtimes=['omlx','mtplx']+(['omlx-native'] if any(n in (labels or []) for n in ['omlx-ar-native','omlx-mtp-native']) else [])
    for name in runtimes:
        package='omlx' if name.startswith('omlx') else name
        venv=omlx_venv('omlx-ar-native' if name=='omlx-native' else 'omlx-ar') if package=='omlx' else TRIAL/name/'venv'
        v=venv/'bin/python'
        code="import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ['mlx','mlx-lm',"+repr(package)+"]}))"
        info['engines'][name]=json.loads(command([v,'-c',code]).stdout)
        info['engines'][name]['runtime_venv']=str(venv)
        if package=='omlx':
            code="""import omlx,json,hashlib
from pathlib import Path
from omlx.custom_kernels import native_kernel_status
root=Path(omlx.__file__).parent/'custom_kernels'
print(json.dumps({'status':native_kernel_status(),'binary_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ['.so','.dylib','.metallib']}}))
"""
            info['engines'][name]['native_kernels']=json.loads(command([v,'-c',code]).stdout)
    for name,path in [('original',TRIAL/'omlx/models'/MODEL),('omlx_compat',TRIAL/'omlx/omlx-models'/MODEL)]:
        info[name]={f:digest(json.loads((path/f).read_text())) for f in ['config.json','tokenizer_config.json','model.safetensors.index.json'] if (path/f).exists()}
    info['checkpoint']=json.loads((TRIAL/'omlx/trial-metadata.json').read_text())
    if any(n in (labels or []) for n in ['omlx-ar-native','omlx-mtp-native']):
        from .host import native_overlay_info
        overlay=native_overlay_info('omlx-mtp-native' if 'omlx-mtp-native' in labels else 'omlx-ar-native')
        selected=Path(os.environ.get('BENCH_OMLX_NATIVE_MODEL_DIR',str(TRIAL/'omlx/omlx-models')))/MODEL
        info['native_controls']={'model_directory':str(selected.resolve()),'model_config_sha256':hashlib.sha256((selected/'config.json').read_bytes()).hexdigest(),
                                 'log_level':os.environ.get('BENCH_OMLX_LOG_LEVEL','info').lower()}
        if overlay: info['mtp_norm_overlay']=overlay
    version=command(['/opt/homebrew/bin/ollama','--version'],check=False)
    import re
    info['engines']['ollama']={'version':re.findall(r'\b0\.\d+\.\d+\b',version.stdout+version.stderr)}
    from .host import HOME
    manifest=HOME/'.ollama/models/manifests/registry.ollama.ai/library/qwen3.8-flash-next/125b-mlx'
    data=json.loads(manifest.read_text())
    info['engines']['ollama']['model_manifest_sha256']=hashlib.sha256(manifest.read_bytes()).hexdigest()
    info['engines']['ollama']['config_digest']=data['config']['digest']
    info['engines']['ollama']['layers']=len(data['layers'])
    for layer in data['layers']:
        if 'template' in layer['mediaType']:
            path=HOME/'.ollama/models/blobs'/layer['digest'].replace(':','-')
            info['engines']['ollama']['template']=path.read_text()
    pin_inputs(root/'manifest.json',info)


async def measured(root, endpoint, jobs, concurrency, name, force=False):
    if endpoint['cache_condition']=='cold-prefix':
        jobs=render_jobs(jobs,TOKENIZER)
    if force: name+='-process-'+str(time.time_ns())
    path=root/name
    fingerprint=digest({'jobs':jobs,'concurrency':concurrency,'label':endpoint['label'],'cache_requested':endpoint['cache_condition']})
    completed=load_completed(path,fingerprint)
    if completed is not None: return completed
    if path.exists():
        # Preserve incomplete evidence; a fresh attempt gets its own directory.
        path.rename(path.with_name(path.name+'-incomplete-'+str(time.time_ns())))
    before=memory_sample()
    server_log=Path(endpoint['server_log'])
    log_offset=server_log.stat().st_size
    stop=threading.Event()
    samples=[]
    def sample():
        while not stop.wait(2):
            samples.append(memory_sample())
    sampler=threading.Thread(target=sample,daemon=True); sampler.start()
    emit(root,'trial_start',engine=endpoint['label'],condition=name,requests=len(jobs),concurrency=concurrency)
    try:
        result=await run_trial(endpoint,jobs,concurrency,path)
    finally:
        stop.set(); sampler.join(timeout=10)
    after=memory_sample()
    save_json(path/'host-telemetry.json',{'before':before,'samples':samples,'after':after})
    if endpoint['label'].startswith('mtplx'):
        for suffix in ['metrics','health']:
            try: save_json(path/(suffix+'.json'),json_http('http://127.0.0.1:8002/'+suffix))
            except Exception as e: emit(root,'telemetry_error',detail=str(e))
    with server_log.open('rb') as log:
        log.seek(log_offset); new_log=log.read().decode(errors='replace')
    (path/'server-log-excerpt.txt').write_text(new_log)
    evidence=cache_evidence(result['requests'],new_log)
    result['cache_evidence']=evidence
    result['valid_for_cold_comparison']=evidence['observed']=='cold'
    result['input_payload_sha256']=digest(jobs)
    result['prompt_token_audit']=[{'request_id':j['id'],'expected':j.get('expected_input_tokens'),'reported':r['usage'].get('prompt_tokens'),'prompt_sha256':j.get('prompt_sha256')} for j,r in zip(jobs,result['requests'])]
    result['process_to_trial_terminal_s']=max(r['terminal_s'] for r in result['requests'])-endpoint['process_started_s']
    save_json(path/'trial.json',result)
    emit(root,'trial_done',engine=endpoint['label'],condition=name,makespan_s=round(result['makespan_s'],3),successful=result['successful_requests'],aggregate_tok_s=result['aggregate_tok_s'],cache=evidence)
    if result['successful_requests']!=len(jobs):
        raise RuntimeError('Incomplete requests in '+str(path))
    if endpoint['cache_condition']=='cold-prefix':
        if any(a['expected']!=a['reported'] for a in result['prompt_token_audit']):
            raise RuntimeError('Canonical prompt token counts differ; inspect '+str(path))
        allowed=evidence['observed']=='cold' or (endpoint['label']=='ollama-ar' and evidence['observed']=='header_only')
        if not allowed: raise RuntimeError('Cold-prefix cache state not verified: '+str(path))
    save_json(path/'complete.json',{'input_sha256':fingerprint,'trial_sha256':digest(result)})
    return result


async def run_experiment(project, stage='pilot', run_id=None, selected_engines=None):
    global TOKENIZER
    if stage not in ['pilot','cache-pilot','calibrate','main','warm']: raise ValueError('Unknown timing stage: '+stage)
    labels=resolve_engines(selected_engines)
    if stage in ['main','warm'] and os.environ.get('BENCH_OMLX_LOG_LEVEL','info').lower()!='info':
        raise ValueError('Primary main/warm timing requires INFO logging')
    project=Path(project).resolve()
    from transformers import AutoTokenizer
    TOKENIZER=AutoTokenizer.from_pretrained(TRIAL/'omlx/models'/MODEL,local_files_only=True,trust_remote_code=False)
    # Validate optional template dependencies before changing any running services.
    render_jobs([{'id':'preflight','messages':[{'role':'user','content':'Test'}],'tools':[]}],TOKENIZER)
    run_id=run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+stage
    (project/'runs').mkdir(exist_ok=True,mode=0o700)
    root=project/'runs'/run_id
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    env={n:json.loads((project/'private'/(n+'.json')).read_text()) for n in ['hermes','openclaw']}
    env['plain']={'messages':[{'role':'system','content':'You are a helpful assistant. Answer the user directly.'}],'tools':[]}
    pin_inputs(root/'prompt-manifest.json',{n:{'sha256':digest(v),'tools':len(v['tools'])} for n,v in env.items()})
    pin_inputs(root/'envelopes.private.json',env)
    perf=performance_tasks()
    quality=quality_tasks()
    pin_inputs(root/'tasks.json',{'performance':perf,'quality':quality})
    source={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (project/'qwen_bench').glob('*.py') if p.name in ['client.py','metrics.py','workloads.py','experiment.py','host.py','launch.py','mtp_validation.py','mtp_norm_overlay.py']}
    pin_inputs(root/'frozen-inputs.json',{'stage':stage,'engines':labels,'source':source,'prompts':digest(env),'tasks':digest({'performance':perf,'quality':quality}),
              'isolation_scheme':'native-warm-chat' if stage=='warm' else 'post-template-two-word-v1'})
    provenance(root,labels)
    if stage in ['main','warm'] and 'omlx-mtp-native' in labels:
        from .host import native_overlay_info
        from .mtp_validation import verify_norm_diagnostic
        proof=os.environ.get('BENCH_MTP_ACCEPTANCE_RUN')
        if not proof: raise ValueError('Full native MTP timing requires BENCH_MTP_ACCEPTANCE_RUN')
        pin_inputs(root/'mtp-acceptance-proof.json',verify_norm_diagnostic(Path(proof),native_overlay_info('omlx-mtp-native')))
    receipt=root/('restore-'+str(time.time_ns())+'.json')
    emit(root,'experiment_start',stage=stage,engines=labels,receipt=str(receipt))
    with isolated(receipt):
        repetitions=3 if stage=='main' else 1
        for repeat in range(repetitions):
            order=labels[repeat%len(labels):]+labels[:repeat%len(labels)]
            for label in order:
                process_root=root/f'engine-{repeat}-{label}-{time.time_ns()}'
                with engine(label,process_root,warm_cache=stage=='warm') as endpoint:
                    # Common small warmup, outside measured conditions; prompt state is isolated.
                    warm={'id':'warmup','profile':'plain','messages':[{'role':'system','content':'Warmup only.'},{'role':'user','content':'Explain the difference between latency and throughput.'}],'max_tokens':64}
                    await measured(root,endpoint,[warm],1,f'warmup-r{repeat}-{label}',force=True)
                    if label=='ollama-ar': save_json(process_root/'loaded-models.json',json_http('http://127.0.0.1:11434/api/ps'))
                    if stage=='cache-pilot':
                        jobs=isolate_jobs(build_jobs(env,perf),950)
                        await measured(root,endpoint,jobs,4,f'cache-pilot-{label}-c4')
                    elif stage in ['pilot','calibrate']:
                        jobs=build_jobs(env,perf[:4],4)
                        for j in jobs: j['max_tokens']=64
                        if stage=='calibrate': jobs=jobs[:2]
                        for c in ([1,2,4] if stage=='pilot' else [1]):
                            await measured(root,endpoint,isolate_jobs(jobs,10+c),c,f'pilot-r{repeat}-{label}-c{c}')
                    elif stage=='warm':
                        priming=build_jobs(env,perf[:2],2)
                        for job in priming: job['max_tokens']=64
                        await measured(root,endpoint,priming,1,f'prefix-prime-{label}',force=True)
                        for c in [1,2,4]:
                            await measured(root,endpoint,build_jobs(env,perf),c,f'warm-throughput-{label}-c{c}')
                    else:
                        cs=[4,1,2]; cs=cs[repeat%3:]+cs[:repeat%3]
                        for c in cs:
                            jobs=isolate_jobs(build_jobs(env,perf),100+repeat*10+c)
                            await measured(root,endpoint,jobs,c,f'throughput-r{repeat}-{label}-c{c}')
                        # Five matched single/pair baselines, distributed across three engine blocks.
                        for k in range(2 if repeat<2 else 1):
                            singles={profile:{'id':profile,'task_id':'perf-00','profile':profile,'messages':copy.deepcopy(env[profile]['messages'])+[{'role':'user','content':perf[0]['prompt']}],'tools':env[profile]['tools'],'max_tokens':512} for profile in ['plain','hermes','openclaw']}
                            for profile,job in singles.items():
                                key=f'single-{profile}-r{repeat}-{k}'
                                variant=int(digest(key)[:8],16)
                                await measured(root,endpoint,isolate_jobs([job],variant),1,key+'-'+label)
                            for left,right in [('plain','plain'),('hermes','hermes'),('openclaw','openclaw'),('hermes','openclaw')]:
                                pair=[copy.deepcopy(singles[left]),copy.deepcopy(singles[right])]
                                for i,j in enumerate(pair): j['id']+='-'+str(i)
                                key=f'pair-{left}-{right}-r{repeat}-{k}'
                                await measured(root,endpoint,isolate_jobs(pair,int(digest(key)[:8],16)),2,key+'-'+label)
        if stage=='main':
            # Generate quality responses only after all speed measurements finish.
            for label in labels:
                conditions=quality_conditions(env,quality)
                for c,jobs in conditions.items():
                    # Fresh engine preserves identical C1/C4 prompt bytes without KV reuse.
                    with engine(label,root/f'engine-quality-c{c}-{label}-{time.time_ns()}') as endpoint:
                        warm={'id':'warmup','profile':'plain','messages':[{'role':'user','content':'Explain latency in one paragraph.'}],'max_tokens':64}
                        await measured(root,endpoint,[warm],1,f'warmup-quality-c{c}-{label}',force=True)
                        await measured(root,endpoint,jobs,c,f'quality-{label}-c{c}')
        emit(root,'timing_complete')
    emit(root,'services_restored')
    return str(root)
