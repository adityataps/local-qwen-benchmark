"""Execute the notebook on the Mac Studio, retaining outputs even on a cell error."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
nb=nbformat.read(root/'Benchmark.ipynb',as_version=4)
client=NotebookClient(nb,timeout=None,kernel_name=os.environ.get('BENCH_KERNEL_NAME','qwen-benchmark'),resources={'metadata':{'path':str(root)}})
try:
    client.execute()
finally:
    import os
    output=root/('Benchmark-'+os.environ.get('BENCH_STAGE','analysis')+'-executed.ipynb')
    nbformat.write(nb,output)
    run_id=os.environ.get('BENCH_RUN_ID')
    if run_id and (root/'runs'/run_id).exists():
        import time
        nbformat.write(nb,root/'runs'/run_id/(f'notebook-{os.environ.get("BENCH_STAGE","analysis")}-{time.time_ns()}.ipynb'))
    print(str(output),flush=True)
