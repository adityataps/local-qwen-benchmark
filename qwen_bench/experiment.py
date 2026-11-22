"""Counterbalanced experiments and append-only condition checkpoints."""

import asyncio
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time

from .client import run_trial, save_json
from .host import engine, isolated, json_http, memory_sample, command, TRIAL, MODEL
from .workloads import build_jobs, digest, performance_tasks, quality_tasks

ENGINES=['mtplx-mtp','omlx-ar','mtplx-ar','ollama-ar']


def isolate_jobs(jobs, variant):
    out=copy.deepcopy(jobs)
    for i,j in enumerate(out):
        marker=f'<benchmark_isolation>{variant:012b} {i:08b}</benchmark_isolation>\n'
        if j['messages'] and j['messages'][0]['role']=='system':
            j['messages'][0]['content']=marker+j['messages'][0]['content']
        else: j['messages'].insert(0,{'role':'system','content':marker})
        j['request_sha256']=digest(j)
    return out


def emit(root, name, **fields):
    event={'event':name,'utc':datetime.now(timezone.utc).isoformat(),**fields}
    line=json.dumps(event)
    print(line,flush=True)
    with (root/'progress.jsonl').open('a') as f: f.write(line+'\n')


def provenance(root):
    from importlib import metadata
    info={'hardware':command(['/usr/sbin/system_profiler','SPHardwareDataType']).stdout,
          'os':command(['/usr/bin/sw_vers']).stdout,'python':command(['/usr/bin/which','python3']).stdout,
          'engines':{},'weight_comparison':'oMLX and MTPLX share tensor payloads; Ollama uses its existing mixed NVFP4/MXFP8 package and is a practical configuration comparison.'}
    for name in ['omlx','mtplx']:
        v=TRIAL/name/'venv/bin/python'
        code="import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ['mlx','mlx-lm',"+repr(name)+"]}))"
        info['engines'][name]=json.loads(command([v,'-c',code]).stdout)
    for name,path in [('original',TRIAL/'omlx/models'/MODEL),('omlx_compat',TRIAL/'omlx/omlx-models'/MODEL)]:
        info[name]={f:digest(json.loads((path/f).read_text())) for f in ['config.json','tokenizer_config.json','model.safetensors.index.json'] if (path/f).exists()}
    info['checkpoint']=json.loads((TRIAL/'omlx/trial-metadata.json').read_text())
    save_json(root/'manifest.json',info)


async def measured(root, endpoint, jobs, concurrency, name):
    path=root/name
    if (path/'trial.json').exists():
        return json.loads((path/'trial.json').read_text())
    if path.exists():
        # Preserve incomplete evidence; a fresh attempt gets its own directory.
        path.rename(path.with_name(path.name+'-incomplete-'+str(time.time_ns())))
    before=memory_sample()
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
    counts=[r['usage'].get('prompt_tokens_details',{}).get('cached_tokens') for r in result['requests']]
    result['cached_token_counts']=counts
    result['input_payload_sha256']=digest(jobs)
    save_json(path/'trial.json',result)
    emit(root,'trial_done',engine=endpoint['label'],condition=name,makespan_s=round(result['makespan_s'],3),successful=result['successful_requests'],aggregate_tok_s=result['aggregate_tok_s'],cache_counts=counts)
    if result['successful_requests']!=len(jobs):
        raise RuntimeError('Incomplete requests in '+str(path))
    return result


async def run_experiment(project, stage='pilot', run_id=None, selected_engines=None):
    if stage not in ['pilot','main','warm']: raise ValueError('Unknown timing stage: '+stage)
    project=Path(project).resolve()
    run_id=run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+stage
    (project/'runs').mkdir(exist_ok=True,mode=0o700)
    root=project/'runs'/run_id
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    env={n:json.loads((project/'private'/(n+'.json')).read_text()) for n in ['hermes','openclaw']}
    env['plain']={'messages':[{'role':'system','content':'You are a helpful assistant. Answer the user directly.'}],'tools':[]}
    save_json(root/'prompt-manifest.json',{n:{'sha256':digest(v),'tools':len(v['tools'])} for n,v in env.items()})
    perf=performance_tasks()
    quality=quality_tasks()
    save_json(root/'tasks.json',{'performance':perf,'quality':quality})
    provenance(root)
    labels=selected_engines or ENGINES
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
                    await measured(root,endpoint,[warm],1,f'warmup-r{repeat}-{label}')
                    if stage=='pilot':
                        jobs=build_jobs(env,perf[:4],4)
                        for j in jobs: j['max_tokens']=64
                        for c in [1,2,4]:
                            await measured(root,endpoint,isolate_jobs(jobs,10+c),c,f'pilot-r{repeat}-{label}-c{c}')
                    elif stage=='warm':
                        priming=build_jobs(env,perf[:2],2)
                        for job in priming: job['max_tokens']=64
                        await measured(root,endpoint,priming,1,f'prefix-prime-{label}')
                        for c in [1,2,4]:
                            await measured(root,endpoint,build_jobs(env,perf),c,f'warm-throughput-{label}-c{c}')
                    else:
                        cs=[1,2,4]; cs=cs[repeat%3:]+cs[:repeat%3]
                        for c in cs:
                            jobs=isolate_jobs(build_jobs(env,perf),100+repeat*10+c)
                            await measured(root,endpoint,jobs,c,f'throughput-r{repeat}-{label}-c{c}')
                        # Five plain baseline measurements per engine, distributed across blocks.
                        for k in range(2 if repeat<2 else 1):
                            job={'id':'plain','task_id':'perf-00','profile':'plain','messages':copy.deepcopy(env['plain']['messages'])+[{'role':'user','content':perf[0]['prompt']}],'max_tokens':512}
                            await measured(root,endpoint,isolate_jobs([job],500+repeat*10+k),1,f'plain-r{repeat}-{label}-{k}')
        if stage=='main':
            # Generate quality responses only after all speed measurements finish.
            for label in labels:
                with engine(label,root/f'engine-quality-{label}-{time.time_ns()}') as endpoint:
                    warm={'id':'warmup','profile':'plain','messages':[{'role':'user','content':'Explain latency in one paragraph.'}],'max_tokens':64}
                    await measured(root,endpoint,[warm],1,f'warmup-quality-{label}')
                    jobs=[]
                    for task in quality:
                        for profile in ['hermes','openclaw']:
                            j=build_jobs({n:env[profile] for n in ['hermes','openclaw']},[task],1)[0]
                            j['profile']=profile; j['id']=profile+'-'+task['id']; jobs.append(j)
                    await measured(root,endpoint,isolate_jobs(jobs,700),1,f'quality-{label}-c1')
                    await measured(root,endpoint,isolate_jobs(jobs[-8:],701),4,f'quality-{label}-c4')
        emit(root,'timing_complete')
    emit(root,'services_restored')
    return str(root)
