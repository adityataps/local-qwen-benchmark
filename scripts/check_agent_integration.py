"""Bounded, read-only actual-agent check after the isolated timing pipeline."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


BACKEND = 'http://127.0.0.1:8002/v1'
PROFILES = ('hermes', 'openclaw')


@contextmanager
def relay(target, fixture_value, allowed_tools, first_barrier=None, ready_s=None):
    parsed=urllib.parse.urlsplit(target)
    if parsed.scheme!='http' or parsed.hostname!='127.0.0.1' or parsed.path!='/v1':
        raise ValueError('Integration target must be an explicit loopback /v1 endpoint')
    events = []
    evidence = {'requests': events, 'first_dispatch_offset_s': None}
    dispatched = False
    lock=threading.Lock();opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path!='/v1/models':self.send_error(404);return
            try:
                with opener.open(target+'/models',timeout=15) as response:body=response.read()
                self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
            except Exception:self.send_error(502)
        def do_POST(self):
            if self.path!='/v1/chat/completions':self.send_error(404);return
            body=self.rfile.read(int(self.headers.get('Content-Length','0')))
            try:payload=json.loads(body)
            except ValueError:self.send_error(400);return
            nonlocal dispatched
            names={t.get('function',{}).get('name') for t in payload.get('tools',[])}
            if not names<=allowed_tools:
                with lock:
                    events.append({'allowed': False})
                self.send_error(400,'Unexpected tool schema');return
            messages=payload.get('messages',[])
            tool_messages=[m for m in messages if m.get('role')=='tool']
            with lock:
                first = not dispatched
                dispatched = True
                events.append({'allowed': True, 'has_tool_result': bool(tool_messages),
                               'contains_fixture': fixture_value in json.dumps(payload),
                               'fixture_in_tool_result': any(fixture_value in json.dumps(m.get('content', ''))
                                                             for m in tool_messages)})
            try:
                if first and first_barrier is not None:first_barrier.wait(timeout=120)
                if first:
                    with lock:
                        evidence['first_dispatch_offset_s'] = time.monotonic() - ready_s if ready_s is not None else 0.0
                request=urllib.request.Request(target+'/chat/completions',body,{'Content-Type':'application/json','Authorization':'Bearer benchmark'})
                with opener.open(request,timeout=240) as response:
                    self.send_response(response.status);self.send_header('Content-Type',response.headers.get('Content-Type','text/event-stream'));self.end_headers()
                    for line in response:self.wfile.write(line);self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception:self.send_error(502,'Loopback backend request failed')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:yield f'http://127.0.0.1:{server.server_port}/v1',evidence
    finally:server.shutdown();server.server_close()


def build_hermes_agent(base_url, fixture, agent_factory=None):
    if agent_factory is None:
        sys.path.insert(0, str(Path.home() / '.hermes/hermes-agent'))
        import hermes_bootstrap  # noqa: F401
        from run_agent import AIAgent
        agent_factory = AIAgent
    agent=agent_factory(model='qwen3.8-flash-next-mtplx',api_key='benchmark',base_url=base_url,
                  enabled_toolsets=['file'],max_iterations=4,max_tokens=512,run_budget_seconds=210,
                  quiet_mode=True,save_trajectories=False,skip_memory=True,skip_context_files=True,
                  skip_background_review=True,fallback_model={},cwd=str(Path(fixture).parent),platform='cli',
                  request_overrides={'temperature':0,'extra_body':{'chat_template_kwargs':{'enable_thinking':False}}})
    agent.tools=[t for t in agent.tools if t.get('function',{}).get('name')=='read_file']
    if len(agent.tools)!=1:raise RuntimeError('Hermes read-only tool unavailable')
    if 'read_file' not in agent.valid_tool_names:
        raise RuntimeError('Hermes reader is unavailable for execution')
    agent.valid_tool_names = {'read_file'}
    return agent


def hermes_worker(base_url, fixture, output):
    agent = build_hermes_agent(base_url, fixture)
    prompt=fixture_prompt(fixture)
    result=agent.run_conversation(prompt)
    Path(output).write_text(json.dumps(result,ensure_ascii=False,default=str)+'\n')


def openclaw_command(url, fixture):
    workspace = Path(fixture).parent
    state = workspace / 'state'
    state.mkdir(mode=0o700)
    home = Path.home()
    runtime = home / '.openclaw/runtime/current'
    model = 'qwen3.8-flash-next-mtplx'
    primary = 'benchmarklocal/' + model
    provider = {
        'baseUrl': url, 'api': 'openai-completions', 'apiKey': 'benchmark',
        'models': [{'id': model, 'name': 'Read-only integration', 'reasoning': False,
                    'input': ['text'], 'contextWindow': 65536, 'maxTokens': 512}],
    }
    override = {
        'models': {'providers': {'benchmarklocal': provider}},
        'agents': {'defaults': {'workspace': str(workspace), 'model': {'primary': primary, 'fallbacks': []}}},
        'tools': {'allow': ['read'], 'deny': ['skills_read'], 'toolSearch': False},
    }
    return [str(runtime / 'bin/bun'), str(runtime / 'lib/node_modules/openclaw/openclaw.mjs'),
            'agent', 'exec', '--config', str(home / '.openclaw/openclaw.json'),
            '--config-override', json.dumps(override), '--state-dir', str(state),
            '--cwd', str(workspace), '--model', primary, '--thinking', 'off',
            '--timeout', '210', '--json', fixture_prompt(fixture)]


def fixture_prompt(path):
    return ('Use the file-reading tool to read exactly '+str(path)+'. Return only the value of its result property. '
            'Read no other files. Do not use the network, delegate, send messages, or write files.')


def json_result(text):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != '{':
            continue
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            continue
        if (not text[end:].strip() and isinstance(value, dict)
                and {'final', 'ok', 'status'} <= value.keys()):
            return value
    raise ValueError('OpenClaw final JSON missing')


def launch_client(profile, url, fixture):
    workspace = fixture.parent
    env = {**os.environ, 'NO_COLOR': '1', 'NO_PROXY': '127.0.0.1,localhost',
           'PATH': str(Path.home() / '.local/bin') + ':/opt/homebrew/bin:/usr/bin:/bin'}
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy',
                'ANTHROPIC_API_KEY', 'OPENAI_API_KEY', 'OPENROUTER_API_KEY'):
        env.pop(key, None)
    if profile == 'hermes':
        python = next((Path.home() / '.hermes/tools').glob('python-*/bin/python3'), None)
        if python is None:
            raise FileNotFoundError('Hermes interpreter missing')
        args = [str(python), '-I', str(Path(__file__).resolve()), '--hermes-worker', url,
                str(fixture), str(workspace / 'result.private.json')]
    else:
        args = openclaw_command(url, fixture)
    with (workspace / 'stdout.private.log').open('w') as out, (workspace / 'stderr.private.log').open('w') as err:
        process = subprocess.Popen(args, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=err, start_new_session=True)
        try:
            return process.wait(timeout=240), False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            return process.returncode, True


def run_client(profile, root, barrier, ready):
    from qwen_bench.client import save_json
    workspace = root / profile
    workspace.mkdir(mode=0o700)
    expected = profile.upper() + '-' + uuid.uuid4().hex
    fixture = workspace / 'input.json'
    save_json(fixture, {'result': expected})
    fixture_digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    allowed = {'read_file'} if profile == 'hermes' else {'read'}
    with relay(BACKEND, expected, allowed, barrier, ready) as (url, observations):
        started = time.monotonic()
        try:
            returncode, timed_out = launch_client(profile, url, fixture)
        except (FileNotFoundError, PermissionError):
            barrier.abort()
            returncode, timed_out = None, False
        elapsed = time.monotonic() - started
    save_json(workspace / 'launch.private.json', {'returncode': returncode, 'timed_out': timed_out,
                                                  'end_to_end_s': elapsed})
    save_json(workspace / 'relay.private.json', {'fixture_sha256': fixture_digest, **observations})


def duration(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def relay_outcome(receipt):
    events = receipt['requests']
    offset = receipt['first_dispatch_offset_s']
    if not isinstance(events, list) or (offset is not None and not duration(offset)):
        raise ValueError('Invalid relay observations')
    accepted = []
    for event in events:
        if type(event) is not dict or any(type(flag) is not bool for flag in event.values()):
            raise ValueError('Invalid relay event')
        if event == {'allowed': False}:
            continue
        if (set(event) != {'allowed', 'has_tool_result', 'contains_fixture', 'fixture_in_tool_result'}
                or not event['allowed'] or (event['fixture_in_tool_result'] and
                                           not (event['has_tool_result'] and event['contains_fixture']))):
            raise ValueError('Inconsistent relay event')
        accepted.append(event)
    if offset is not None and not accepted:
        raise ValueError('Dispatch without a request')
    return {'llm_requests': len(accepted), 'rejected_toolsets': len(events) - len(accepted),
            'tool_result_requests': sum(event['has_tool_result'] for event in accepted),
            'tool_result_contains_fixture': any(event['fixture_in_tool_result'] for event in accepted),
            'first_request_contained_fixture': bool(accepted and accepted[0]['contains_fixture']),
            'first_dispatch_offset_s': offset}


def read_client(root, profile):
    workspace = root / profile
    final_path = workspace / ('result.private.json' if profile == 'hermes' else 'stdout.private.log')
    launch_bytes = (workspace / 'launch.private.json').read_bytes()
    relay_bytes = (workspace / 'relay.private.json').read_bytes()
    fixture_bytes = (workspace / 'input.json').read_bytes()
    final_bytes = final_path.read_bytes() if final_path.exists() else None
    bindings = {key: hashlib.sha256(data).hexdigest() if data is not None else None for key, data in (
        ('launch', launch_bytes), ('relay', relay_bytes), ('fixture', fixture_bytes), ('final', final_bytes))}
    launch = json.loads(launch_bytes)
    if (set(launch) != {'returncode', 'timed_out', 'end_to_end_s'} or type(launch['timed_out']) is not bool
            or (launch['returncode'] is not None and type(launch['returncode']) is not int)
            or not duration(launch['end_to_end_s']) or (launch['returncode'] is None and launch['timed_out'])):
        raise ValueError('Invalid client launch receipt')
    relay_receipt = json.loads(relay_bytes)
    if relay_receipt['fixture_sha256'] != bindings['fixture']:
        raise ValueError('Fixture differs from the one observed by the relay')
    observed = relay_outcome(relay_receipt)
    expected = json.loads(fixture_bytes)['result']
    if not isinstance(expected, str) or not re.fullmatch(profile.upper() + '-[a-f0-9]{32}', expected):
        raise ValueError('Invalid probe fixture')
    final = None
    framework_ok = False
    if final_bytes is not None:
        try:
            result = json.loads(final_bytes) if profile == 'hermes' else json_result(final_bytes.decode())
            if isinstance(result, dict):
                final = result.get('final_response' if profile == 'hermes' else 'final')
                if profile == 'hermes':
                    framework_ok = (result.get('completed', True) is True
                                    and not any(result.get(k) for k in ('failed', 'partial', 'interrupted', 'error')))
                else:
                    framework_ok = result.get('ok') is True and result.get('status') == 'ok'
        except (UnicodeError, ValueError):
            pass
    exact = isinstance(final, str) and final.strip() == expected
    success = (launch['returncode'] == 0 and not launch['timed_out'] and exact and framework_ok
               and observed['first_dispatch_offset_s'] is not None and observed['llm_requests'] >= 2
               and observed['tool_result_requests'] >= 1 and observed['tool_result_contains_fixture']
               and not observed['first_request_contained_fixture'] and observed['rejected_toolsets'] == 0)
    return {'profile': profile, 'success': success, 'exact_final_value': exact, **launch, **observed}, bindings


def pipeline_digest(project):
    from qwen_bench.host import verified_restoration
    data = (project / 'pipeline-status.json').read_bytes()
    state = json.loads(data)
    if state.get('status') != 'complete':
        raise ValueError('Complete the timing/grading pipeline before actual-agent checks')
    ids = [state.get(key) for key in ('main_run_id', 'warm_run_id')]
    if any(not isinstance(i, str) or not re.fullmatch(r'[\w-]+', i) for i in ids) or ids[0] == ids[1]:
        raise ValueError('Invalid pipeline run identity')
    for run_id in ids:
        receipts = list((project / 'runs' / run_id).glob('restore-*.json'))
        if not receipts or not all(verified_restoration(json.loads(p.read_bytes())) for p in receipts):
            raise ValueError('Pipeline restoration/config integrity is unverified')
    return hashlib.sha256(data).hexdigest()


def protected_hashes(snapshot):
    hashes = snapshot.get('config_hashes')
    if not isinstance(hashes, dict) or not hashes or any(
            not isinstance(key, str) or not Path(key).is_absolute() or not isinstance(value, str)
            or not re.fullmatch('[a-f0-9]{64}', value) for key, value in hashes.items()):
        raise ValueError('Missing or invalid protected configuration hashes')
    homes = {Path(key).parent.parent for key in hashes if Path(key).parts[-2:] == ('.hermes', 'config.yaml')}
    if len(homes) != 1 or str(homes.pop() / '.openclaw/openclaw.json') not in hashes:
        raise ValueError('Protected Hermes and OpenClaw configurations must both be present')
    if any(s['plist'] not in hashes for s in snapshot.get('services', [])):
        raise ValueError('Missing protected service configuration hash')
    return hashes


def configuration_receipts(root):
    hashes, bindings = [], {}
    for phase in ('before', 'after'):
        data = (root / f'configuration-{phase}.private.json').read_bytes()
        hashes.append(protected_hashes(json.loads(data)))
        bindings[phase] = hashlib.sha256(data).hexdigest()
    return hashes[0] == hashes[1], bindings


def outcome(root, pipeline_sha256):
    unchanged, config_bindings = configuration_receipts(root)
    if not unchanged:
        raise ValueError('Protected configuration changed during the integration probe')
    clients, bindings = [], {}
    for profile in PROFILES:
        row, bindings[profile] = read_client(root, profile)
        clients.append(row)
    offsets = [row['first_dispatch_offset_s'] for row in clients]
    return {'schema_version': 1, 'target_configuration': 'production-mtplx-restored',
            'concurrent_clients': 2, 'restricted_to_file_read': True, 'timing_comparison_eligible': False,
            'clients': clients, 'configuration_hashes_unchanged': True,
            'first_dispatch_gap_s': abs(offsets[0] - offsets[1]) if None not in offsets else None,
            'status': 'complete' if all(row['success'] for row in clients) else 'failed',
            'receipt_sha256': {'pipeline': pipeline_sha256, 'configuration': config_bindings, 'clients': bindings}}


def verify_saved_integration(project, summary_path):
    project = Path(project)
    path = Path(summary_path)
    try:
        if path.name != 'summary.json' or path.resolve().parent.parent != (project / 'runs').resolve():
            raise ValueError('Integration summary must belong to this project')
        summary = json.loads(path.read_bytes())
        computed = outcome(path.parent, pipeline_digest(project))
        # Canonical JSON also distinguishes a boolean from an integer when comparing receipts.
        fields = {key: summary[key] for key in computed}
        if (set(summary) != set(computed) | {'started_utc', 'finished_utc'}
                or json.dumps(fields, sort_keys=True) != json.dumps(computed, sort_keys=True)):
            raise ValueError('Integration summary differs from retained evidence')
        return summary
    except (OSError, KeyError, TypeError, AttributeError, UnicodeError) as exc:
        raise ValueError('Missing or invalid retained integration evidence') from exc


def run(project, run_id):
    project = Path(project)
    sys.path.insert(0, str(project))
    from qwen_bench.host import snapshot
    from qwen_bench.client import save_json
    pipeline_sha256 = pipeline_digest(project)
    if not isinstance(run_id, str) or not re.fullmatch(r'[\w-]+', run_id):
        raise ValueError('Invalid integration run directory')
    root = project / 'runs' / run_id
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    summary = {'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'failed',
               'clients': [], 'configuration_hashes_unchanged': None}
    try:
        try:
            before = snapshot()
            save_json(root / 'configuration-before.private.json', before)
            protected_hashes(before)
            barrier = threading.Barrier(len(PROFILES))
            ready = time.monotonic()
            with ThreadPoolExecutor(max_workers=len(PROFILES)) as pool:
                futures = [pool.submit(run_client, profile, root, barrier, ready) for profile in PROFILES]
                for future in futures:
                    future.result()
        finally:
            save_json(root / 'configuration-after.private.json', snapshot())
            summary['configuration_hashes_unchanged'], _ = configuration_receipts(root)
        summary.update(outcome(root, pipeline_sha256))
    finally:
        summary['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_json(root / 'summary.json', summary)
    return verify_saved_integration(project, root / 'summary.json')


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--hermes-worker':
        hermes_worker(*sys.argv[2:]);return
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.cwd());parser.add_argument('--run-id',default='20261124-actual-agent-integration')
    parser.add_argument('--run',action='store_true',help='Explicitly execute local agent tool calls after pipeline completion')
    args=parser.parse_args();project=args.project.resolve()
    if args.run:summary=run(project,args.run_id)
    else:
        sys.path.insert(0, str(project))
        summary = verify_saved_integration(project, project / 'runs' / args.run_id / 'summary.json')
    print(json.dumps(summary,indent=2))
    if summary['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
