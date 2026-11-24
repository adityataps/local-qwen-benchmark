"""Bounded, read-only actual-agent check after the isolated timing pipeline."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


@contextmanager
def relay(target, fixture_value, allowed_tools, first_barrier=None, ready_s=None):
    parsed=urllib.parse.urlsplit(target)
    if parsed.scheme!='http' or parsed.hostname!='127.0.0.1' or parsed.path!='/v1':
        raise ValueError('Integration target must be an explicit loopback /v1 endpoint')
    evidence={'llm_requests':0,'tool_result_requests':0,'tool_result_contains_fixture':False,
              'first_request_contained_fixture':False,'rejected_toolsets':0,'first_dispatch_offset_s':None}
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
            names={t.get('function',{}).get('name') for t in payload.get('tools',[])}
            if not names<=allowed_tools:
                with lock:evidence['rejected_toolsets']+=1
                self.send_error(400,'Unexpected tool schema');return
            messages=payload.get('messages',[])
            tool_messages=[m for m in messages if m.get('role')=='tool']
            with lock:
                first=evidence['llm_requests']==0
                evidence['llm_requests']+=1
                if first:evidence['first_request_contained_fixture']=fixture_value in json.dumps(messages)
                if tool_messages:evidence['tool_result_requests']+=1
                evidence['tool_result_contains_fixture']|=any(fixture_value in json.dumps(m.get('content','')) for m in tool_messages)
            try:
                if first and first_barrier is not None:first_barrier.wait(timeout=120)
                if first:evidence['first_dispatch_offset_s']=time.monotonic()-(ready_s or time.monotonic())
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


def hermes_worker(base_url, fixture, output):
    sys.path.insert(0,str(Path.home()/'.hermes/hermes-agent'))
    import hermes_bootstrap  # noqa: F401
    from run_agent import AIAgent
    agent=AIAgent(model='qwen3.8-flash-next-mtplx',api_key='benchmark',base_url=base_url,
                  enabled_toolsets=['file'],max_iterations=4,max_tokens=512,run_budget_seconds=210,
                  quiet_mode=True,save_trajectories=False,skip_memory=True,skip_context_files=True,
                  skip_background_review=True,fallback_model={},cwd=str(Path(fixture).parent),platform='cli',
                  request_overrides={'temperature':0,'extra_body':{'chat_template_kwargs':{'enable_thinking':False}}})
    agent.tools=[t for t in agent.tools if t.get('function',{}).get('name')=='read_file']
    if len(agent.tools)!=1:raise RuntimeError('Hermes read-only tool unavailable')
    prompt=fixture_prompt(fixture)
    result=agent.run_conversation(prompt)
    Path(output).write_text(json.dumps(result,ensure_ascii=False,default=str)+'\n')


def fixture_prompt(path):
    return ('Use the file-reading tool to read exactly '+str(path)+'. Return only the value of its result property. '
            'Read no other files. Do not use the network, delegate, send messages, or write files.')


def json_result(text):
    for index,char in enumerate(text):
        if char!='{':continue
        try:value=json.JSONDecoder().raw_decode(text[index:])[0]
        except ValueError:continue
        if isinstance(value,dict) and 'final' in value and 'ok' in value:return value
    raise ValueError('OpenClaw final JSON missing')


def run(project,run_id):
    sys.path.insert(0,str(project))
    from qwen_bench.host import snapshot,verified_restoration
    from qwen_bench.client import save_json
    state=json.loads((project/'pipeline-status.json').read_text())
    if state.get('status')!='complete':raise RuntimeError('Complete the timing/grading pipeline before actual-agent checks')
    for key in ['main_run_id','warm_run_id']:
        receipts=list((project/'runs'/state[key]).glob('restore-*.json'))
        if not receipts or not all(verified_restoration(json.loads(p.read_text())) for p in receipts):
            raise RuntimeError('Pipeline restoration/config integrity is unverified')
    root=project/'runs'/run_id;root.mkdir(parents=True,exist_ok=False,mode=0o700)
    before=snapshot();save_json(root/'configuration-before.private.json',before)
    summary={'schema_version':1,'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),
             'target_configuration':'production-mtplx-restored','concurrent_clients':2,
             'restricted_to_file_read':True,'timing_comparison_eligible':False,'clients':[]}
    ready=time.monotonic();barrier=threading.Barrier(2)
    def client(profile):
        workspace=root/profile;workspace.mkdir(mode=0o700)
        expected=profile.upper()+'-'+uuid.uuid4().hex
        fixture=workspace/'input.json';fixture.write_text(json.dumps({'result':expected})+'\n')
        output=workspace/'result.private.json'
        allowed={'read_file'} if profile=='hermes' else {'read'}
        with relay('http://127.0.0.1:8002/v1',expected,allowed,barrier,ready) as (url,evidence):
            env={**os.environ,'NO_COLOR':'1','NO_PROXY':'127.0.0.1,localhost','PATH':str(Path.home()/'.local/bin')+':/opt/homebrew/bin:/usr/bin:/bin'}
            for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy','ANTHROPIC_API_KEY','OPENAI_API_KEY','OPENROUTER_API_KEY']:env.pop(key,None)
            if profile=='hermes':
                python=next((Path.home()/'.hermes/tools').glob('python-*/bin/python3'))
                args=[str(python),'-I',str(Path(__file__).resolve()),'--hermes-worker',url,str(fixture),str(output)]
            else:
                h=Path.home();runtime=h/'.openclaw/runtime/current';model='qwen3.8-flash-next-mtplx'
                override={'models':{'providers':{'benchmarklocal':{'baseUrl':url,'api':'openai-completions','apiKey':'benchmark','models':[{'id':model,'name':'Read-only integration','reasoning':False,'input':['text'],'contextWindow':65536,'maxTokens':512}]}}},'agents':{'defaults':{'workspace':str(workspace),'model':{'primary':'benchmarklocal/'+model,'fallbacks':[]}}},'tools':{'allow':['read']}}
                args=[str(runtime/'bin/bun'),str(runtime/'lib/node_modules/openclaw/openclaw.mjs'),'agent','exec','--config',str(h/'.openclaw/openclaw.json'),'--config-override',json.dumps(override),'--state-dir',str(workspace/'state'),'--cwd',str(workspace),'--model','benchmarklocal/'+model,'--thinking','off','--timeout','210','--json',fixture_prompt(fixture)]
            started=time.monotonic();timed_out=False
            with (workspace/'stdout.private.log').open('w') as out,(workspace/'stderr.private.log').open('w') as err:
                process=subprocess.Popen(args,cwd=workspace,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
                try:process.wait(timeout=240)
                except subprocess.TimeoutExpired:
                    timed_out=True;os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            final=''
            try:
                result=json.loads(output.read_text()) if profile=='hermes' else json_result((workspace/'stdout.private.log').read_text())
                final=str(result.get('final_response','') if profile=='hermes' else result.get('final',''))
            except (ValueError,OSError):pass
            success=(process.returncode==0 and not timed_out and expected in final and evidence['tool_result_contains_fixture'] and evidence['tool_result_requests']>0 and not evidence['first_request_contained_fixture'] and evidence['rejected_toolsets']==0)
            return {'profile':profile,'success':success,'returncode':process.returncode,'timed_out':timed_out,
                    'exact_final_value':final.strip()==expected,'end_to_end_s':time.monotonic()-started,**evidence}
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:summary['clients']=list(pool.map(client,['hermes','openclaw']))
        after=snapshot();save_json(root/'configuration-after.private.json',after)
        summary['configuration_hashes_unchanged']=before['config_hashes']==after['config_hashes']
        dispatch=[c['first_dispatch_offset_s'] for c in summary['clients']]
        summary['first_dispatch_gap_s']=abs(dispatch[0]-dispatch[1]) if all(x is not None for x in dispatch) else None
        summary['status']='complete' if all(c['success'] for c in summary['clients']) and summary['configuration_hashes_unchanged'] else 'failed'
    except BaseException as exc:
        summary.update(status='failed',error_type=type(exc).__name__)
        raise
    finally:
        summary['finished_utc']=datetime.now(timezone.utc).isoformat();save_json(root/'summary.json',summary)
    return summary


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--hermes-worker':
        hermes_worker(*sys.argv[2:]);return
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.cwd());parser.add_argument('--run-id',default='20261124-actual-agent-integration')
    parser.add_argument('--run',action='store_true',help='Explicitly execute local agent tool calls after pipeline completion')
    args=parser.parse_args();project=args.project.resolve()
    if args.run:summary=run(project,args.run_id)
    else:summary=json.loads((project/'runs'/args.run_id/'summary.json').read_text())
    print(json.dumps(summary,indent=2))
    if summary['status']!='complete':raise SystemExit(1)


if __name__=='__main__':main()
