"""Mac Studio service isolation with a durable restoration receipt."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import fcntl
import json
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import time
import urllib.request

from .client import save_json

HOME=Path.home()
TRIAL=HOME/'.local/share/llm-serving-trial'
MODEL='Qwen3.8-Flash-Next-MTPLX-Optimized-Speed'
GUI=f'gui/{os.getuid()}'
ACTIVE_RECEIPT=None


def omlx_venv(label='omlx-ar'):
    native=label in ['omlx-ar-native','omlx-mtp-native']
    variable='BENCH_OMLX_NATIVE_VENV' if native else 'BENCH_OMLX_VENV'
    path=Path(os.environ.get(variable,str(TRIAL/('omlx-native' if native else 'omlx')/'venv'))).expanduser().resolve()
    for name in ['python','omlx']:
        if not (path/'bin'/name).is_file():
            raise FileNotFoundError('Incomplete oMLX environment: '+str(path/'bin'/name))
    return path


def native_overlay_info(label, model_dir=None):
    if label not in ['omlx-ar-native','omlx-mtp-native']: return None
    manifest=os.environ.get('BENCH_MTP_NORM_OVERLAY_MANIFEST')
    required=label=='omlx-mtp-native' or 'BENCH_OMLX_NATIVE_MODEL_DIR' in os.environ
    if not manifest:
        if required: raise ValueError('Native MTP/custom view requires its verified norm-overlay manifest')
        return None
    from .mtp_norm_overlay import verify_overlay
    approval=verify_overlay(Path(manifest))
    selected=Path(model_dir) if model_dir is not None else Path(os.environ.get('BENCH_OMLX_NATIVE_MODEL_DIR',str(TRIAL/'omlx/omlx-models')))
    if omlx_venv(label)!=Path(approval['overlay']).resolve() or (selected/MODEL).resolve()!=Path(approval['model_view']).resolve():
        raise ValueError('Native runtime/model directory differs from verified norm overlay')
    return approval


def verified_restoration(receipt):
    return receipt.get('restored') is True and receipt.get('restore_errors')==[] and receipt.get('config_hashes_changed')==[]


def command(args, check=True, **kwargs):
    return subprocess.run([str(x) for x in args],capture_output=True,text=True,check=check,**kwargs)


def json_http(url, body=None, timeout=5):
    req=urllib.request.Request(url,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json','Authorization':'Bearer benchmark'})
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.load(r)


def restoration_actions(receipt):
    return {'bootstrap':[s['plist'] for s in receipt['services'] if s['loaded']],
            'bootstrap_commands':[['/bin/launchctl','bootstrap',s.get('domain',GUI),s['plist']] for s in receipt['services'] if s['loaded']],
            'resume':receipt.get('frozen',[])}


@contextmanager
def exclusive_lock(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as handle:
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another benchmark owns this Mac Studio') from None
        try: yield handle
        finally: fcntl.flock(handle,fcntl.LOCK_UN)


def pid_start(pid):
    r=command(['/bin/ps','-p',str(pid),'-o','lstart='],check=False)
    return r.stdout.strip() if r.returncode==0 else None


def snapshot():
    services=[]
    for name in ['ai.hermes.gateway','com.homelab.hermes-dashboard','com.homelab.mtplx','com.homelab.ollama']:
        p=HOME/'Library/LaunchAgents'/(name+'.plist')
        if p.exists():
            domains=[domain for domain in [GUI,f'user/{os.getuid()}'] if command(['/bin/launchctl','print',domain+'/'+name],check=False).returncode==0]
            if domains:
                services.extend({'label':name,'plist':str(p),'loaded':True,'domain':domain,'target':domain+'/'+name} for domain in domains)
            else: services.append({'label':name,'plist':str(p),'loaded':False,'domain':GUI,'target':GUI+'/'+name})
    paths=[HOME/'.hermes/config.yaml',HOME/'.openclaw/openclaw.json']+[Path(s['plist']) for s in services]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}
    return {'created_utc':datetime.now(timezone.utc).isoformat(),'executor':{'pid':os.getpid(),'start':pid_start(os.getpid())},'services':services,'config_hashes':hashes,'frozen':[],'restored':False}


def restore(receipt_path):
    path=Path(receipt_path)
    r=json.loads(path.read_text())
    errors=[]
    executor=r.get('executor',{})
    external_executor=not r.get('restored') and executor.get('pid') not in (None,os.getpid()) and pid_start(executor['pid'])==executor.get('start')
    if external_executor:
        # Prevent an orphaned notebook from starting another engine during recovery.
        os.kill(executor['pid'],signal.SIGSTOP)
    for worker in r.get('engines',[]):
        identity=worker
        if worker.get('pidfile') and Path(worker['pidfile']).exists():
            identity=json.loads(Path(worker['pidfile']).read_text())
        pid=identity.get('pid')
        if pid and pid_start(pid)==identity.get('start'):
            try:
                if os.getpgid(pid)!=identity['pgid'] or identity['pgid']!=pid:
                    raise RuntimeError('Benchmark process-group identity mismatch')
                os.killpg(pid,signal.SIGTERM)
                deadline=time.monotonic()+10
                while time.monotonic()<deadline:
                    state=command(['/bin/ps','-p',str(pid),'-o','stat='],check=False).stdout.strip()
                    if not state or state.startswith('Z'): break
                    time.sleep(.05)
                else: os.killpg(pid,signal.SIGKILL)
            except ProcessLookupError: pass
            except Exception as e: errors.append({'engine_pid':pid,'error':str(e)})
    if errors:
        r.update(restored=False,restore_errors=errors); save_json(path,r)
        raise RuntimeError('Cannot safely restore production backend until benchmark exits')
    # Bootstrap backends before releasing clients. Never start a service absent at snapshot.
    actions=restoration_actions(r)
    for service in [s for s in r['services'] if s['loaded']]:
        plist=service['plist']; domain=service.get('domain',GUI)
        label=plistlib.loads(Path(plist).read_bytes())['Label']
        target=service.get('target',domain+'/'+label)
        if command(['/bin/launchctl','print',target],check=False).returncode:
            result=command(['/bin/launchctl','bootstrap',domain,plist],check=False)
            if result.returncode: errors.append({'service':label,'error':result.stderr})
        if label in ['com.homelab.mtplx','com.homelab.ollama']:
            port=8002 if label.endswith('mtplx') else 11434
            url=f'http://127.0.0.1:{port}/'+('health' if port==8002 else 'api/version')
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                state=command(['/bin/launchctl','print',target],check=False).stdout
                import re
                owner=re.search(r'^\s*pid = (\d+)',state,re.M)
                listeners=command(['/usr/sbin/lsof','-t','-nP','-iTCP:'+str(port),'-sTCP:LISTEN'],check=False).stdout.split()
                try:
                    json_http(url,timeout=2)
                    if owner and owner.group(1) in listeners: break
                except Exception: pass
                time.sleep(1)
            else: errors.append({'service':label,'error':'Production listener/health ownership not verified'})
    for item in actions['resume']:
        if pid_start(item['pid'])==item['start']:
            try: os.kill(item['pid'],signal.SIGCONT)
            except ProcessLookupError: pass
    changed=[p for p,h in r['config_hashes'].items() if not Path(p).exists() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    r.update(restored=not errors,restore_errors=errors,config_hashes_changed=changed,restored_utc=datetime.now(timezone.utc).isoformat())
    save_json(path,r)
    if external_executor and pid_start(executor['pid'])==executor.get('start'):
        os.kill(executor['pid'],signal.SIGKILL)
    if errors: raise RuntimeError('Service restoration failed; inspect '+str(path))
    return r


@contextmanager
def isolated(receipt_path):
    global ACTIVE_RECEIPT
    with exclusive_lock(HOME/'.local/share/qwen-serving-benchmark.lock') as lock:
        lock.seek(0)
        previous=lock.read().strip()
        if previous and Path(previous).exists() and not json.loads(Path(previous).read_text()).get('restored'):
            raise RuntimeError('Recover the previous experiment first: '+previous)
        lock.seek(0); lock.truncate(); lock.write(str(Path(receipt_path).resolve())); lock.flush()
        previous_active=ACTIVE_RECEIPT
        ACTIVE_RECEIPT=Path(receipt_path)
        try:
            with _isolate_services(receipt_path) as receipt: yield receipt
        finally: ACTIVE_RECEIPT=previous_active


@contextmanager
def _isolate_services(receipt_path):
    path=Path(receipt_path)
    if path.exists(): raise FileExistsError('Refusing to overwrite restoration receipt')
    r=snapshot()
    save_json(path,r)
    try:
        # Freeze GUI roots and all children; launchd sees them alive and does not respawn them.
        lines=command(['/bin/ps','-axo','pid=,ppid=,comm=']).stdout.splitlines()
        processes=[]
        for line in lines:
            bits=line.strip().split(None,2)
            if len(bits)==3: processes.append((int(bits[0]),int(bits[1]),bits[2]))
        selected={pid for pid,ppid,name in processes if ('/Hermes.app/Contents/MacOS/' in name or '/OpenClaw.app/Contents/MacOS/' in name or name in ('openclaw-gateway','openclaw-node-worker'))}
        while True:
            more={pid for pid,ppid,name in processes if ppid in selected}
            if more<=selected: break
            selected|=more
        for pid in sorted(selected):
            started=pid_start(pid)
            if started:
                r['frozen'].append({'pid':pid,'start':started})
                save_json(path,r)
                try: os.kill(pid,signal.SIGSTOP)
                except ProcessLookupError: pass
        for service in r['services']:
            if service['loaded']:
                command(['/bin/launchctl','bootout',service.get('target',GUI+'/'+service['label'])])
        time.sleep(3)
        yield r
    finally:
        completed=restore(path)
        if not verified_restoration(completed):
            raise RuntimeError('Service restoration/config integrity not verified; inspect '+str(path))


def memory_sample():
    return {'utc':datetime.now(timezone.utc).isoformat(), 't':time.monotonic(),
        'vm_stat':command(['/usr/bin/vm_stat']).stdout,
        'swap':command(['/usr/sbin/sysctl','vm.swapusage']).stdout.strip(),
        'pressure':command(['/usr/bin/memory_pressure','-Q'],check=False).stdout.strip(),
        'processes':command(['/bin/ps','-axo','pid=,rss=,pcpu=,comm=']).stdout,
        'thermal':command(['/usr/bin/pmset','-g','therm'],check=False).stdout.strip()}


@contextmanager
def engine(label, root, max_concurrency=4, warm_cache=False, omlx_mtp_enabled=False, omlx_model_dir=None):
    native_overlay_info(label,omlx_model_dir)
    root=Path(root); root.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'PATH':'/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin','NO_COLOR':'1'}
    env.pop('ANTHROPIC_API_KEY',None)
    env.pop('OMLX_SUPERVISED',None)
    for port in ['11434','8001','8002']:
        listeners=command(['/usr/sbin/lsof','-nP','-iTCP:'+port,'-sTCP:LISTEN'],check=False)
        if listeners.stdout.strip(): raise RuntimeError('An inference listener is already active on '+port)
    started=time.monotonic()
    endpoint={'label':label,'extras':{},'cache_condition':'warm-prefix' if warm_cache else 'cold-prefix'}
    endpoint['server_log']=str(root/'server.log')
    endpoint['process_started_s']=started
    if label.startswith('mtplx'):
        v=TRIAL/'mtplx/venv/bin'
        mode='mtp' if label=='mtplx-mtp' else 'ar'
        args=[v/'mtplx','serve','--model',TRIAL/'omlx/models'/MODEL,'--model-id','qwen-benchmark','--host','127.0.0.1','--port','8002','--no-auth','--scheduler-mode','serial','--generation-mode',mode,'--profile','turbo','--context-window','65536','--max-tokens','2048','--warmup-tokens','0','--stream-interval','1','--ssd-session-cache','off','--ssd-session-cache-dir',root/'session-bank']
        if mode=='mtp': args+=['--load-mtp','--depth','3']
        env.update(MTPLX_CONFIG=str(root/'config.toml'),MTPLX_GPU_KEEPALIVE_ATTENTIVE_S='0')
        endpoint.update(base_url='http://127.0.0.1:8002/v1',model='qwen-benchmark')
        if not warm_cache: endpoint['extras']['metadata']={'cache_mode':'bypass'}
        health='http://127.0.0.1:8002/health'
    elif label in ['omlx-ar','omlx-ar-native','omlx-mtp-native']:
        v=omlx_venv(label)/'bin'
        omlx_mtp_enabled=omlx_mtp_enabled or label=='omlx-mtp-native'
        settings="from pathlib import Path; from omlx.model_settings import ModelSettings,ModelSettingsManager; m=ModelSettingsManager(Path("+repr(str(root))+")); m.set_settings("+repr(MODEL)+",ModelSettings(max_context_window=65536,max_tokens=2048,mtp_enabled="+repr(bool(omlx_mtp_enabled))+",chat_template_kwargs={'enable_thinking':False},is_default=True))"
        command([v/'python','-c',settings],env=env)
        if omlx_model_dir is not None:
            model_dir=Path(omlx_model_dir)
        elif label in ['omlx-ar-native','omlx-mtp-native']:
            model_dir=Path(os.environ.get('BENCH_OMLX_NATIVE_MODEL_DIR',str(TRIAL/'omlx/omlx-models')))
        else:
            model_dir=TRIAL/'omlx/omlx-models'
        args=[v/'omlx','serve','--model-dir',model_dir,'--base-path',root,'--host','127.0.0.1','--port','8001','--max-concurrent-requests',str(max_concurrency),'--no-hf-cache','--headless']
        args+=['--log-level',os.environ.get('BENCH_OMLX_LOG_LEVEL','info').lower()]
        args+=['--paged-ssd-cache-dir',root/'cache','--paged-ssd-cache-max-size','4GB','--hot-cache-max-size','1GB'] if warm_cache else ['--no-cache']
        endpoint.update(base_url='http://127.0.0.1:8001/v1',model=MODEL)
        endpoint['runtime_venv']=str(v.parent)
        endpoint.update(mtp_requested=bool(omlx_mtp_enabled),model_directory=str(model_dir))
        health='http://127.0.0.1:8001/health'
    elif label=='ollama-ar':
        args=['/opt/homebrew/bin/ollama','serve']
        env.update(OLLAMA_HOST='127.0.0.1:11434',OLLAMA_CONTEXT_LENGTH='65536',OLLAMA_NUM_PARALLEL=str(max_concurrency),OLLAMA_MAX_LOADED_MODELS='1',OLLAMA_KEEP_ALIVE='-1',OLLAMA_FLASH_ATTENTION='1',OLLAMA_KV_CACHE_TYPE='f16')
        endpoint.update(base_url='http://127.0.0.1:11434/v1',model='qwen3.8-flash-next:125b-mlx',comparison_group='different Ollama NVFP4/MXFP8 weights; practical comparison')
        endpoint['extras']={'reasoning_effort':'none'}
        health='http://127.0.0.1:11434/api/version'
    else: raise ValueError(label)
    save_json(root/'launch.json',{'command':[str(x) for x in args],'endpoint':endpoint})
    with (root/'server.log').open('w') as log:
        if ACTIVE_RECEIPT is None: raise RuntimeError('Engine startup requires an isolated service receipt')
        identity_path=root/'process.json'
        receipt=json.loads(ACTIVE_RECEIPT.read_text())
        receipt.setdefault('engines',[]).append({'pidfile':str(identity_path),'root':str(root)})
        save_json(ACTIVE_RECEIPT,receipt)
        # The worker publishes identity, then waits for the durable receipt before exec.
        process=subprocess.Popen([sys.executable,'-m','qwen_bench.launch',str(root),*[str(x) for x in args]],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+10
            while not identity_path.exists():
                if process.poll() is not None or time.monotonic()>deadline: raise RuntimeError('Engine identity handshake failed')
                time.sleep(.02)
            (root/'go').write_text('receipt persisted')
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                if process.poll() is not None: raise RuntimeError(f'{label} exited; inspect {root}/server.log')
                try:
                    info=json_http(health)
                    break
                except Exception: time.sleep(1)
            else: raise TimeoutError(label+' health deadline')
            save_json(root/'startup.json',{'process_to_http_health_s':time.monotonic()-started,'model_load_s':None,'model_load_note':'HTTP readiness is not model-load time; first inference cold-start completion is recorded separately.','health':info})
            yield endpoint
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL); process.wait(timeout=10)
            time.sleep(3)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='restore': print(json.dumps(restore(sys.argv[2]),indent=2))
