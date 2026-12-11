"""Execute the bounded agent notebook and retain evidence even on failure."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

source=Path(__file__).resolve().parents[1]
project=Path(os.environ.get('BENCH_PROJECT',str(source))).resolve()
run_id=os.environ.get('BENCH_RUN_ID','20261124-actual-agent-integration')
notebook=nbformat.read(source/'notebooks/AgentIntegration.ipynb',as_version=4)
client=NotebookClient(notebook,timeout=600,kernel_name=os.environ.get('BENCH_KERNEL_NAME','qwen-benchmark'),resources={'metadata':{'path':str(source)}})
try:client.execute()
finally:
    destination=project/'runs'/run_id
    if destination.exists():nbformat.write(notebook,destination/'AgentIntegration-executed.ipynb')
    else:nbformat.write(notebook,project/'AgentIntegration-executed.ipynb')
