#!/bin/bash
# Full rerun of the Qwen4 serving benchmark in one downtime window (about 14 h), with MTPLX 3.0 added.
# Doubles as a reproducibility check: seeds and turn salts match the 2026-12-04/05 runs, so cell
# orders and warm prompts are the same as then.
#
#   [STOP_AT=HH:MM] nohup windows/full_rerun.sh [tag] >/dev/null 2>&1 &     (detached; tag default: today)
#
# Runtimes (one fresh server per runtime, per repetition):
#   ollama-baseline  Ollama + qwen4:35b-a3b on :11434 (same env as the original windows)
#   omlx-mtp-off     oMLX 0.8.5, MTP off   (harness/start_omlx.sh ... false)
#   omlx-mtp-on      oMLX 0.8.5, MTP on    (harness/start_omlx.sh ... true; the production config)
#   mtplx-dflash     MTPLX 3.0 default: lossless DFlash2 block drafting (harness/start_mtplx.sh ... block-drafter)
#   mtplx-mtp        MTPLX 3.0 with the built-in MTP head                (harness/start_mtplx.sh ... mtp)
#   mtplx-off        MTPLX 3.0 without speculation (repetitions only: its autoregressive path reuses
#                    no prefix cache, so warm cells would run cold)
# Steps, in order (each step is skipped once STOP_AT has passed, default 18:00):
#   1. OpenClaw screen (Phase 3): 12 cells + anchors, every runtime except mtplx-off   -> runs/screen-<tag>/
#   2. OpenClaw repetitions (Phase 4): warm thinking-on C1/C2/C4, 3 reps, all six runtimes, order
#      rotated per rep, identical prompts within a rep                                  -> runs/final-<tag>/
#   3. Hermes screen                                                                    -> runs/hermes-screen-<tag>/
#   4. Hermes repetitions                                                               -> runs/hermes-final-<tag>/
#   5. Phase 5: the 8 scored tasks through Hermes and headless OpenClaw on oMLX MTP on  -> runs/phase5/p5-<tag>/
# Production: ops/ops.sh down 16 at the start (the watchdog restores it after 16 h if this script
# dies); the EXIT trap always runs ops/ops.sh up. Each server's prefix caches are deleted when it
# stops (an oMLX server can fill 50 GB); its logs stay. A step is skipped when less than 60 GB is free.
# Progress: runs/full-rerun-<tag>.log; runs/full-rerun-<tag>.done marks the end.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$HERE"   # the qwen4/ folder (also when sourced)
export TMPDIR="$(getconf DARWIN_USER_TEMP_DIR)"
export PATH="$HOME/.openclaw/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
TAG="${1:-$(date +%Y%m%d)}"
LOG="runs/full-rerun-$TAG.log"; DONE="runs/full-rerun-$TAG.done"
STOP_HHMM="${STOP_AT:-18:00}"   # no new step after this clock time (next occurrence)
STOP_AT=$(date -j -f '%H:%M' "$STOP_HHMM" +%s); [ "$STOP_AT" -le "$(date +%s)" ] && STOP_AT=$(date -j -v+1d -f '%H:%M' "$STOP_HHMM" +%s)
CELLS=c1-warm-thinkon,c2-warm-thinkon,c4-warm-thinkon
MODEL_OMLX=Qwen4-35B-A3B-oQ4e-mtp
MODEL_OLLAMA=qwen4:35b-a3b
SCREEN_RT="ollama-baseline omlx-mtp-off omlx-mtp-on mtplx-dflash mtplx-mtp"
FINAL_RT=(ollama-baseline omlx-mtp-off omlx-mtp-on mtplx-off mtplx-mtp mtplx-dflash)
mkdir -p runs logs
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
free_gb() { df -g "$HERE/runs" | awk 'NR==2 {print $4}'; }
can_go() {  # step-name: false once STOP_AT has passed or the disk is nearly full
  if [ "$(date +%s)" -ge "$STOP_AT" ]; then say "$STOP_HHMM reached: skipping $1 and everything after"; return 1; fi
  if [ "$(free_gb)" -lt 60 ]; then say "only $(free_gb) GB free: skipping $1 and everything after"; return 1; fi
}
free_port() {
  local pids; pids="$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)"; [ -z "$pids" ] && return 0
  kill $pids 2>/dev/null
  for _ in $(seq 1 45); do lsof -tiTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1 || return 0; sleep 2; done
  kill -9 $(lsof -tiTCP:"$1" -sTCP:LISTEN) 2>/dev/null; sleep 3
}
restore() {
  trap - EXIT
  say "== restore"
  free_port 8003; free_port 11434
  ops/ops.sh up >>"$LOG" 2>&1
  say "restored: $(ops/ops.sh status | tr '\n' ';')"
  date '+%F %T' >"$DONE"
}

start_server() {  # server-name runtime -> sets URL MODEL SLOG EXTRA; returns 1 on failure
  local srv=$1 rt=$2 ok=0
  SLOG="runs/servers/$srv/server.log"; EXTRA=(); URL=http://127.0.0.1:8003/v1
  case "$rt" in
    ollama-baseline)
      free_port 11434; mkdir -p "runs/servers/$srv"
      OLLAMA_HOST=127.0.0.1:11434 OLLAMA_CONTEXT_LENGTH=65536 OLLAMA_NUM_PARALLEL=4 OLLAMA_KV_CACHE_TYPE=q8_0 \
        OLLAMA_FLASH_ATTENTION=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=60m \
        nohup /opt/homebrew/opt/ollama/bin/ollama serve >"$SLOG" 2>&1 &
      for _ in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && ok=1 && break; sleep 2; done
      /opt/homebrew/opt/ollama/bin/ollama --version >"runs/servers/$srv/version.txt" 2>&1
      URL=http://127.0.0.1:11434/v1; MODEL=$MODEL_OLLAMA; SLOG=""; EXTRA=(--effort-off none) ;;
    omlx-mtp-off) harness/start_omlx.sh "$srv" false >>"$LOG" 2>&1 && ok=1; MODEL=$MODEL_OMLX ;;
    omlx-mtp-on)  harness/start_omlx.sh "$srv" true >>"$LOG" 2>&1 && ok=1; MODEL=$MODEL_OMLX ;;
    mtplx-dflash) harness/start_mtplx.sh "$srv" block-drafter >>"$LOG" 2>&1 && ok=1 ;;
    mtplx-mtp)    harness/start_mtplx.sh "$srv" mtp >>"$LOG" 2>&1 && ok=1 ;;
    mtplx-off)    harness/start_mtplx.sh "$srv" off >>"$LOG" 2>&1 && ok=1 ;;
  esac
  case "$rt" in mtplx-*) MODEL="$(cat "runs/servers/$srv/served_model.txt" 2>/dev/null)" ;; esac
  [ $ok = 1 ] || { say "ERROR: server $srv ($rt) failed to start"; stop_server "$srv" "$rt"; return 1; }
  [ -n "$SLOG" ] && EXTRA+=(--server-log "$SLOG")
  return 0
}
stop_server() {  # server-name runtime
  case "$2" in
    ollama-baseline) free_port 11434 ;;
    mtplx-*) curl -s -m 10 http://127.0.0.1:8003/health >"runs/servers/$1/health-end.json" 2>/dev/null; free_port 8003 ;;
    *) free_port 8003 ;;
  esac
  local pid; pid="$(cat "runs/servers/$1/server.pid" 2>/dev/null)"   # servers flush caches after closing the port:
  if [ -n "$pid" ]; then                                              # wait for the process itself to exit
    for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
    kill -9 "$pid" 2>/dev/null
  fi
  rm -rf "runs/servers/$1/cache" "runs/servers/$1/session-bank"   # prefix caches only; logs stay
}
report() {  # window-log
  grep -E "done in|FAILED" "$1" | tail -n "$2" | sed "s/^/    /" >>"$LOG"
}

screen_step() {  # run-id jobs
  local run=$1 jobs=$2
  for rt in $SCREEN_RT; do
    can_go "screen $run $rt" || return 1
    local srv="$run-$rt"
    say "== screen $run: $rt ($jobs)"
    start_server "$srv" "$rt" || continue
    python3 -I harness/run_cells.py --label "$rt" --base-url "$URL" --model "$MODEL" --run-id "$run" \
      --jobs "$jobs" ${EXTRA[@]+"${EXTRA[@]}"} >/dev/null 2>&1
    say "   $(grep -c 'done in' "runs/$run/$rt.window.log") of 14 runs done; $(grep -c FAILED "runs/$run/$rt.window.log") failed"
    report "runs/$run/$rt.window.log" 14
    stop_server "$srv" "$rt"
  done
}

final_step() {  # run-id jobs
  local run=$1 jobs=$2 n=${#FINAL_RT[@]}
  for rep in 1 2 3; do
    for i in $(seq 0 $((n - 1))); do
      local rt=${FINAL_RT[$(( (i + 2 * (rep - 1)) % n ))]}   # rotate the order by two places per rep
      can_go "repetitions $run r$rep $rt" || return 1
      local srv="$run-r$rep-$rt"
      say "== $run r$rep: $rt"
      start_server "$srv" "$rt" || continue
      python3 -I harness/run_cells.py --label "$rt" --base-url "$URL" --model "$MODEL" --run-id "$run/r$rep" \
        --jobs "$jobs" --only $CELLS --seed $((20261205 + rep)) --turn-salt "final-r$rep" ${EXTRA[@]+"${EXTRA[@]}"} >/dev/null 2>&1
      report "runs/$run/r$rep/$rt.window.log" 3
      stop_server "$srv" "$rt"
    done
  done
}

phase5_step() {  # run-id
  local run=$1 srv="phase5-$1-omlx-mtp-on"
  can_go "phase 5" || return 1
  say "== phase 5 $run (Hermes + headless OpenClaw, 3 reps) on oMLX MTP on"
  start_server "$srv" omlx-mtp-on || return 0
  mkdir -p "runs/phase5/$run"
  python3 -I phase5/run_phase5.py --run-id "$run" --reps 3 --agents hermes,openclaw --server-log "$SLOG" \
    >>"runs/phase5/$run/window.log" 2>&1
  tail -3 "runs/phase5/$run/window.log" | sed "s/^/    /" >>"$LOG"
  stop_server "$srv" omlx-mtp-on
}

[ "${FULL_RERUN_LIB:-}" = 1 ] && return 0   # sourced for a smoke test: functions only
trap restore EXIT
trap 'exit 1' INT TERM   # a stop signal exits, and the EXIT trap restores production
caffeinate -dimsu -w $$ &
say "== full rerun $TAG start (no new step after $(date -r "$STOP_AT" '+%F %T'); $(free_gb) GB free)"
ops/ops.sh down 16 >>"$LOG" 2>&1
free_port 8003; free_port 11434
screen_step "screen-$TAG" private/jobs.json \
  && final_step "final-$TAG" private/jobs.json \
  && screen_step "hermes-screen-$TAG" private/jobs-hermes.json \
  && final_step "hermes-final-$TAG" private/jobs-hermes.json \
  && phase5_step "p5-$TAG"
say "== full rerun $TAG: steps finished"
