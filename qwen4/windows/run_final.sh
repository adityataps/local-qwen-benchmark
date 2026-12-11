#!/bin/bash
# Phase 4: three repetitions of the warm, thinking-on cells (C1, C2, C4) for the three runtimes.
#
#   windows/run_final.sh [run-id] [jobs-file]    defaults: final-20261205, private/jobs.json (OpenClaw)
#   windows/run_final.sh hermes-final-20261205 private/jobs-hermes.json
#
# Each repetition restarts every server and rotates the runtime order, so drift and restart effects
# spread evenly:   r1: ollama, off, on    r2: off, on, ollama    r3: on, ollama, off
# Within a repetition all runtimes get byte-identical prompts (--turn-salt final-rN), which lets the
# quality check compare MTP on and off reply by reply. Results: runs/<run-id>/rN/<label>__<cell>/.
# Production must already be down (ops.sh down); this script does not restore it.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the qwen4/ folder; cd "$HERE"
RUN="${1:-final-20261205}"
JOBS="${2:-private/jobs.json}"
CELLS=c1-warm-thinkon,c2-warm-thinkon,c4-warm-thinkon
MODEL_OMLX=Qwen4-35B-A3B-oQ4e-mtp
LOG="runs/$RUN/final.log"; mkdir -p "runs/$RUN"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
free_port() {
  local pids; pids="$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)"; [ -z "$pids" ] && return 0
  kill $pids 2>/dev/null
  for _ in $(seq 1 45); do lsof -tiTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1 || return 0; sleep 2; done
  kill -9 $(lsof -tiTCP:"$1" -sTCP:LISTEN) 2>/dev/null; sleep 3
}

run_ollama() {  # rep
  free_port 11434
  OLLAMA_HOST=127.0.0.1:11434 OLLAMA_CONTEXT_LENGTH=65536 OLLAMA_NUM_PARALLEL=4 OLLAMA_KV_CACHE_TYPE=q8_0 \
    OLLAMA_FLASH_ATTENTION=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=60m \
    nohup /opt/homebrew/opt/ollama/bin/ollama serve >>logs/ollama-final.log 2>&1 &
  for _ in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
  python3 -I harness/run_cells.py --label ollama-baseline --base-url http://127.0.0.1:11434/v1 --model qwen4:35b-a3b \
    --run-id "$RUN/r$1" --effort-off none --jobs "$JOBS" --only $CELLS --seed $((20261205 + $1)) --turn-salt "final-r$1" >/dev/null 2>&1
  free_port 11434
}

run_omlx() {  # rep label mtp
  local srv="$(basename "$RUN")-r$1-$2"
  if ! harness/start_omlx.sh "$srv" "$3" >>"$LOG" 2>&1; then say "ERROR: start_omlx $srv failed; skipping"; free_port 8003; return 1; fi
  python3 -I harness/run_cells.py --label "$2" --base-url http://127.0.0.1:8003/v1 --model $MODEL_OMLX \
    --run-id "$RUN/r$1" --server-log "runs/servers/$srv/server.log" --jobs "$JOBS" --only $CELLS --seed $((20261205 + $1)) \
    --turn-salt "final-r$1" >/dev/null 2>&1
  free_port 8003
}

run() {  # rep runtime
  say "== r$1: $2"
  case "$2" in
    ollama) run_ollama "$1" ;;
    off)    run_omlx "$1" omlx-mtp-off false ;;
    on)     run_omlx "$1" omlx-mtp-on true ;;
  esac
  say "== r$1: $2 done"
}

say "== final $RUN: 3 reps x 3 runtimes x ($CELLS)"
for r in "1 ollama off on" "2 off on ollama" "3 on ollama off"; do
  set -- $r; rep=$1; shift
  for rt in "$@"; do run "$rep" "$rt"; done
done
say "== final $RUN: finished"
