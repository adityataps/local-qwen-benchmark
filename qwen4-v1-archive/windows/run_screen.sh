#!/bin/bash
# Phase 3: the full screen, all 12 cells (C1/C2/C4 x cold/warm x thinking on/off) plus start and end
# anchors, for each runtime in turn: Ollama, oMLX MTP off, oMLX MTP on. One server per runtime.
#
#   windows/run_screen.sh <run-id> [jobs-file]
#   windows/run_screen.sh hermes-screen-20261205 private/jobs-hermes.json
#
# Production must already be down (ops.sh down); this script does not restore it.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the qwen4/ folder; cd "$HERE"
RUN="$1"; JOBS="${2:-private/jobs.json}"
MODEL_OMLX=Qwen4-35B-A3B-oQ4e-mtp
LOG="runs/$RUN/screen.log"; mkdir -p "runs/$RUN"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
free_port() {
  local pids; pids="$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)"; [ -z "$pids" ] && return 0
  kill $pids 2>/dev/null
  for _ in $(seq 1 45); do lsof -tiTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1 || return 0; sleep 2; done
  kill -9 $(lsof -tiTCP:"$1" -sTCP:LISTEN) 2>/dev/null; sleep 3
}

say "== screen $RUN with $JOBS: ollama"
free_port 11434
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_CONTEXT_LENGTH=65536 OLLAMA_NUM_PARALLEL=4 OLLAMA_KV_CACHE_TYPE=q8_0 \
  OLLAMA_FLASH_ATTENTION=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=60m \
  nohup /opt/homebrew/opt/ollama/bin/ollama serve >>logs/ollama-screen.log 2>&1 &
for _ in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
python3 -I harness/run_cells.py --label ollama-baseline --base-url http://127.0.0.1:11434/v1 --model qwen4:35b-a3b \
  --run-id "$RUN" --effort-off none --jobs "$JOBS" >/dev/null 2>&1
free_port 11434

for spec in "omlx-mtp-off false" "omlx-mtp-on true"; do
  set -- $spec; srv="$(basename "$RUN")-$1"
  say "== screen $RUN: $1"
  if ! harness/start_omlx.sh "$srv" "$2" >>"$LOG" 2>&1; then say "ERROR: start_omlx $srv failed; skipping"; free_port 8003; continue; fi
  python3 -I harness/run_cells.py --label "$1" --base-url http://127.0.0.1:8003/v1 --model $MODEL_OMLX \
    --run-id "$RUN" --server-log "runs/servers/$srv/server.log" --jobs "$JOBS" >/dev/null 2>&1
  free_port 8003
done
say "== screen $RUN: finished"
