"""Persist worker identity before exec; never load a model before parent acknowledgment."""
import os
from pathlib import Path
import sys
import time
from .client import save_json
from .host import pid_start

root=Path(sys.argv[1])
save_json(root/'process.json',{'pid':os.getpid(),'pgid':os.getpgrp(),'start':pid_start(os.getpid()),'uid':os.getuid()})
deadline=time.monotonic()+15
while not (root/'go').exists():
    if time.monotonic()>deadline: raise SystemExit('Parent did not acknowledge engine receipt')
    time.sleep(.02)
os.execvpe(sys.argv[2],sys.argv[2:],os.environ)
