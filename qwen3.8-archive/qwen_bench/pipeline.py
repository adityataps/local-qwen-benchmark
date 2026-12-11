"""Execute timing, warm replay and capped grading with durable status."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from .client import save_json
from .host import exclusive_lock, restore


def run_pipeline(project, main_id, warm_id):
    project=Path(project).resolve()
    with exclusive_lock(project/'pipeline.lock'):
        state={'status':'running','pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),'main_run_id':main_id,'warm_run_id':warm_id,'stages':[]}
        path=project/'pipeline-status.json'
        save_json(path,state)
        try:
            for stage,run_id in [('main',main_id),('warm',warm_id),('judge',main_id),('analysis',main_id)]:
                entry={'stage':stage,'run_id':run_id,'status':'running','started_utc':datetime.now(timezone.utc).isoformat()}
                state['stages'].append(entry); save_json(path,state)
                with (project/('pipeline-'+stage+'.log')).open('a') as log:
                    result=subprocess.run([sys.executable,'-u',str(project/'scripts/run_notebook.py')],cwd=project,env={**os.environ,'BENCH_STAGE':stage,'BENCH_RUN_ID':run_id},stdout=log,stderr=subprocess.STDOUT)
                entry.update(exit_code=result.returncode,status='complete' if result.returncode==0 else 'failed',finished_utc=datetime.now(timezone.utc).isoformat())
                save_json(path,state)
                if result.returncode:
                    # NBClient has shut its kernel down before the child exits.
                    receipts=sorted((project/'runs'/run_id).glob('restore-*.json'))
                    for receipt in receipts:
                        if not json.loads(receipt.read_text()).get('restored'): restore(receipt)
                    raise RuntimeError('Notebook stage failed: '+stage+'; inspect pipeline-'+stage+'.log')
            from .report import write_report
            write_report(project,main_id,warm_id)
            (project/'last-run.txt').write_text(str(project/'runs'/main_id))
            state['status']='complete'
        except BaseException as e:
            state.update(status='failed',error=type(e).__name__+': '+str(e))
            raise
        finally:
            state['updated_utc']=datetime.now(timezone.utc).isoformat(); save_json(path,state)
        return state


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path.cwd())
    parser.add_argument('--main-id',required=True)
    parser.add_argument('--warm-id',required=True)
    args=parser.parse_args()
    print(json.dumps(run_pipeline(args.project,args.main_id,args.warm_id),indent=2))
