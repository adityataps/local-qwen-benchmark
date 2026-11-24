"""Temporarily mirror the unattended Mac Studio job; exits on completion/failure."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
(root/'runs').mkdir(exist_ok=True,mode=0o700)
transport='ssh -o ControlMaster=no -o ControlPath=none'
source='macstudio:Dev/Experiments/qwen-serving-benchmark/'
deadline=time.monotonic()+24*3600
while time.monotonic()<deadline:
    first=subprocess.run(['rsync','-a','-e',transport,'--exclude=*.tmp',source+'runs/',str(root/'runs')+'/'],capture_output=True,text=True)
    patterns=['Benchmark*.ipynb','REPORT.md','pipeline*.json','pipeline*.log','last-run.txt','requirements-client.lock','prompt-manifest.json','judge-smoke-summary.json']
    second=subprocess.run(['rsync','-a','-e',transport,*['--include='+p for p in patterns],'--exclude=*',source,str(root)+'/'],capture_output=True,text=True)
    state_path=root/'pipeline-status.json'
    now=datetime.now(timezone.utc).isoformat()
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    stage=state.get('stages',[{}])[-1].get('stage','initializing')
    active_id=state.get('stages',[{}])[-1].get('run_id',state.get('main_run_id','20261123-main'))
    main=root/'runs'/active_id
    lines=['# Qwen benchmark status','',f'Updated: {now}',f'Status: **{state.get("status","unknown")}**',f'Stage: **{stage}**','']
    progress=main/'progress.jsonl'
    events=[]
    if progress.exists():
        for line in progress.read_text().splitlines():
            try: events.append(json.loads(line))
            except ValueError: pass
    if events:
        last=events[-1]
        lines+=['Latest event: `'+last.get('event','')+'` — '+last.get('condition',''),'',f'Completed trial events: {sum(e.get("event")=="trial_done" for e in events)}','']
        if last.get('event')=='trial_start':
            finished=len(list((main/last['condition']).glob('*.result.json')))
            lines += [f'Current trial: {finished}/{last.get("requests","?")} requests finished.','']
    lines+=['[Notebook](Benchmark.ipynb) · [Report](REPORT.md) · [Method](README.md)','', 'The main run measures cold full-agent prefixes; the warm chat comparison and Claude grading follow. Agents restore automatically after each timing stage. Ollama uses different weights and separately labelled header-only reuse.','']
    if state.get('error'): lines+=['Pipeline error: '+state['error'],'']
    (root/'STATUS.md').write_text('\n'.join(lines))
    (root/'mirror-status.json').write_text(json.dumps({'updated_utc':now,'rsync_exit_codes':[first.returncode,second.returncode],'pipeline_status':state.get('status')}))
    if first.returncode==second.returncode==0 and state.get('status') in ['complete','failed']:
        # Status may turn terminal during the first transfer; take a final consistent pass.
        final_runs=subprocess.run(['rsync','-a','-e',transport,'--exclude=*.tmp',source+'runs/',str(root/'runs')+'/'],capture_output=True,text=True)
        final_files=subprocess.run(['rsync','-a','-e',transport,*['--include='+p for p in patterns],'--exclude=*',source,str(root)+'/'],capture_output=True,text=True)
        if final_runs.returncode or final_files.returncode:
            time.sleep(60); continue
        if state['status']=='failed':
            from qwen_bench.report import write_report
            write_report(root,state['main_run_id'],state['warm_run_id'])
            with (root/'REPORT.md').open('a') as f: f.write('\n**Run incomplete:** '+state.get('error','pipeline failed')+'\n')
        else:
            from qwen_bench.report import append_obsidian_report
            note=Path.home()/'Local/Obsidian Vault/Personal/Blog/Two Agents, One Qwen - Batching vs MTP on a Mac Studio/Qwen benchmark - Experiment results.md'
            if note.exists() and (root/'REPORT.md').exists():
                for attempt in range(3):
                    try:
                        append_obsidian_report(note,root/'REPORT.md',state['main_run_id'],root/'private'/('obsidian-before-'+state['main_run_id']+'.md'))
                        break
                    except RuntimeError:
                        if attempt==2:
                            with (root/'STATUS.md').open('a') as f: f.write('\nObsidian export deferred because the note was being edited; final results are in REPORT.md.\n')
                        else: time.sleep(1)
        break
    time.sleep(60)
