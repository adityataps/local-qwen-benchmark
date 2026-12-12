#!/bin/zsh
# Run a queue in a production window, detached from the terminal that started it.
#
#   ops/full_run.sh [hours] [queue]     default: 36 h watchdog, bench/queue.txt
#
# What it does, in order:
#   1. ops/ops.sh down <hours>: suspend OpenClaw, stop Hermes and production oMLX, quit Ollama.app, and arm a
#      watchdog that restores production at the deadline if this script never gets to step 3.
#   2. Run the queue under caffeinate (no idle, disk or system sleep), so it doesn't depend on any session
#      or terminal keeping the Mac awake. Finished units are skipped, so rerunning this resumes the queue.
#   3. ops/ops.sh up: restore production, whatever the queue's outcome.
#
# Output: runs/v2/full_run-<UTC>.log (queue and nbconvert output) and runs/ops/ (window events).
# Follow it on the dashboard (http://<mac>:8790) or with `ops/ops.sh status`.
# Stop between units with `touch runs/v2/STOP`; the queue exits and step 3 still runs.
set -u
cd "${0:A:h}/.." || exit 1
hours="${1:-36}"
queue="${2:-bench/queue.txt}"
log="runs/v2/full_run-$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p runs/v2
rm -f runs/v2/STOP

{
  echo "$(date '+%F %T') full run: queue $queue, watchdog ${hours} h"
  ./ops/ops.sh down "$hours" || { echo "$(date '+%F %T') ops.sh down failed; not starting"; exit 1; }
  caffeinate -ims uv run --group notebooks python -m bench.run_queue --queue "$queue"
  code=$?
  echo "$(date '+%F %T') queue exited with $code"
  ./ops/ops.sh up
  echo "$(date '+%F %T') done"
} >>"$log" 2>&1
