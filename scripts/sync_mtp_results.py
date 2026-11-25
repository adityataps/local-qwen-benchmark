"""Mirror the temporary compatibility job and append its final observed report."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
transport='ssh -o ControlMaster=no -o ControlPath=none'
source='macstudio:Dev/Experiments/qwen-mtp-repair/'
deadline=time.monotonic()+24*3600


def transfer():
    (root/'runs').mkdir(exist_ok=True,mode=0o700)
    results=[]
    for args in [
        ['--exclude=*.tmp',source+'runs/',str(root/'runs')+'/'],
        ['--include=validation-status.json','--include=VALIDATION_REPORT.md','--include=validation.log','--exclude=*',source,str(root)+'/']]:
        results.append(subprocess.run(['rsync','-a','-e',transport,*args],capture_output=True,text=True).returncode)
    return results


while time.monotonic()<deadline:
    codes=transfer()
    path=root/'validation-status.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    lines=['# MTP repair validation status','',f'Updated: {datetime.now(timezone.utc).isoformat()}',f'Status: **{state.get("status","syncing")}**','',
        'The metadata-only model view is prepared. Inference waits for the original main/warm timing and service restoration; then synthetic AR/MTP checks run at concurrency 1/2/4.','',
        '[Report](VALIDATION_REPORT.md) · [Design](docs/superpowers/specs/2026-11-23-mtp-metadata-repair-design.md)','']
    if state.get('error'): lines+=['Error: '+state['error'],'']
    (root/'MTP_STATUS.md').write_text('\n'.join(lines))
    if codes==[0,0] and state.get('status') in ['complete','failed']:
        final=transfer()
        report=root/'VALIDATION_REPORT.md'
        if final==[0,0] and report.exists() and '**Status: '+state['status']+'.**' in report.read_text():
            from qwen_bench.report import append_obsidian_report
            note=Path.home()/'Local/Obsidian Vault/Personal/Blog/Two Agents, One Qwen - Batching vs MTP on a Mac Studio/Archive/Qwen benchmark - Experiment results.md'
            if note.exists():
                for attempt in range(3):
                    try:
                        append_obsidian_report(note,report,'mtp-repair-'+state['run_id'],root/'private'/('obsidian-before-'+state['run_id']+'.md'))
                        break
                    except RuntimeError:
                        if attempt==2:
                            with (root/'MTP_STATUS.md').open('a') as f: f.write('\nObsidian export deferred because the note was being edited; the report is available locally.\n')
                        else: time.sleep(1)
            break
    time.sleep(60)
