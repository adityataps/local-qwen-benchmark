#!/bin/bash
# Phase 5 window: start the oMLX MTP-on test server on :8003, run every task through Hermes and
# OpenClaw (run_phase5.py), then stop the test server. Production must already be down (ops.sh down);
# this script does not restore it.
#
#   phase5/run_window.sh <run-id> [reps]
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"; cd "$HERE"
RUN="$1"; REPS="${2:-3}"
SRV="phase5-$RUN-omlx-mtp-on"
LOG="runs/phase5/$RUN/window.log"; mkdir -p "runs/phase5/$RUN"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
free_port() {
  local pids; pids="$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)"; [ -z "$pids" ] && return 0
  kill $pids 2>/dev/null
  for _ in $(seq 1 45); do lsof -tiTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1 || return 0; sleep 2; done
  kill -9 $(lsof -tiTCP:"$1" -sTCP:LISTEN) 2>/dev/null; sleep 3
}

say "== phase5 window $RUN: starting test server $SRV"
if ! harness/start_omlx.sh "$SRV" true >>"$LOG" 2>&1; then say "ERROR: start_omlx $SRV failed"; free_port 8003; exit 1; fi
python3 -I phase5/run_phase5.py --run-id "$RUN" --reps "$REPS" --server-log "runs/servers/$SRV/server.log" 2>&1 | tee -a "$LOG"
free_port 8003
say "== phase5 window $RUN: finished"
