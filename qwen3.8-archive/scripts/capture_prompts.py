"""Capture a fresh OpenClaw request locally; fake completion performs no inference."""

import json
import os
from pathlib import Path
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    root=Path(__file__).resolve().parents[1]
    private=root/'private'
    private.mkdir(exist_ok=True,mode=0o700)
    h=Path.home()
    hermes_python=next((h/'.hermes/tools').glob('python-*/bin/python3'))
    code='''import json,sys
sys.path.insert(0,str(__import__('pathlib').Path.home()/'.hermes/hermes-agent'))
import hermes_bootstrap
from hermes_cli.prompt_size import _build_inspection_agent
from agent.system_prompt import build_system_prompt
a=_build_inspection_agent("cli")
with open(sys.argv[1],"w") as f: json.dump({"messages":[{"role":"system","content":build_system_prompt(a)}],"tools":a.tools},f,ensure_ascii=False)
'''
    subprocess.run([str(hermes_python),'-I','-c',code,str(private/'hermes.json')],cwd=h/'.hermes/hermes-agent',check=True,stdout=subprocess.DEVNULL)
    captures=[]

    class Capture(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            captures.append(payload)
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.end_headers()
            packet={'id':'chatcmpl-capture','object':'chat.completion.chunk','created':1795380000,'model':payload.get('model'),'choices':[{'index':0,'delta':{'role':'assistant','content':'CAPTURED'},'finish_reason':None}]}
            self.wfile.write(('data: '+json.dumps(packet)+'\n\n').encode())
            packet['choices']=[{'index':0,'delta':{},'finish_reason':'stop'}]
            packet['usage']={'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}
            self.wfile.write(('data: '+json.dumps(packet)+'\n\ndata: [DONE]\n\n').encode())
        def do_GET(self):
            self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers()
            self.wfile.write(json.dumps({'object':'list','data':[{'id':'qwen3.8-flash-next-mtplx','object':'model'}]}).encode())

    server=ThreadingHTTPServer(('127.0.0.1',0),Capture)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    cfg=json.loads((h/'.openclaw/openclaw.json').read_text())
    workspace=cfg.get('agents',{}).get('defaults',{}).get('workspace',str(h/'.openclaw/workspace'))
    model='qwen3.8-flash-next-mtplx'
    (private/'openclaw-state').mkdir(exist_ok=True)
    override={'models':{'providers':{'benchmarkcapture':{'baseUrl':f'http://127.0.0.1:{server.server_port}/v1','api':'openai-completions','apiKey':'capture-only','models':[{'id':model,'name':'Qwen benchmark capture','reasoning':True,'input':['text'],'contextWindow':65536,'maxTokens':4096}]}}},'agents':{'defaults':{'model':{'primary':'benchmarkcapture/'+model,'fallbacks':[]}}}}
    runtime=h/'.openclaw/runtime/current'
    command=[str(runtime/'bin/bun'),str(runtime/'lib/node_modules/openclaw/openclaw.mjs'),'agent','exec','--config',str(h/'.openclaw/openclaw.json'),'--config-override',json.dumps(override),'--state-dir',str(private/'openclaw-state'),'--cwd',workspace,'--model','benchmarkcapture/'+model,'--thinking','off','--timeout','120','--json','Return CAPTURED. Do not call tools or change memory/files.']
    try:
        proc=subprocess.run(command,env={**os.environ,'NO_COLOR':'1','PATH':str(h/'.local/bin')+':/opt/homebrew/bin:/usr/bin:/bin'},capture_output=True,text=True,timeout=150)
        (private/'openclaw-capture.stdout').write_text(proc.stdout)
        (private/'openclaw-capture.stderr').write_text(proc.stderr)
        if not captures: raise RuntimeError('No OpenClaw request captured; inspect private stderr')
        payload=captures[0]
        (private/'openclaw-wire.json').write_text(json.dumps(payload,indent=2))
        prefix=[m for m in payload['messages'] if m['role']!='user']
        (private/'openclaw.json').write_text(json.dumps({'messages':prefix,'tools':payload.get('tools',[])},ensure_ascii=False))
        for name in ['hermes','openclaw']:
            data=json.loads((private/(name+'.json')).read_text())
            print(json.dumps({'profile':name,'messages':len(data['messages']),'system_chars':sum(len(str(m.get('content',''))) for m in data['messages']),'tools':len(data['tools'])}))
    finally:
        server.shutdown(); server.server_close()


if __name__=='__main__': main()
