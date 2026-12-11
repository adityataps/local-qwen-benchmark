#!/bin/bash
# Overnight MTPLX 3.0 vs oMLX test window (2026-12-10): repetitions first, then screens, both agents' jobs.
#
#   [STOP_AT=HH:MM] nohup ./mtplx_night.sh [date-tag] >/dev/null 2>&1 &      (about 6.5 h; detached)
#
# Runtimes (one fresh server each, :8003):
#   mtplx-dflash   MTPLX 3.0 default: lossless DFlash2 block drafting  (start_mtplx.sh ... block-drafter)
#   mtplx-mtp      MTPLX 3.0 with the built-in MTP head                 (start_mtplx.sh ... mtp)
#   mtplx-off      MTPLX 3.0 without speculation                        (start_mtplx.sh ... off)
#                  (reference for decode speed and reply text only: MTPLX's autoregressive path
#                  reuses no prefix cache, so its warm cells run cold)
#   omlx-mtp-on    the production config on the test port, as a same-night control (start_omlx.sh)
# 1. ops.sh down 10: pause OpenClaw, stop Hermes, stop prod oMLX; watchdog restores prod after 10 h.
# 2. Repetitions (Phase 4 design): warm thinking-on C1/C2/C4, 3 reps, all four runtimes, order rotated
#    per rep, identical prompts within a rep (--turn-salt). OpenClaw jobs, then Hermes jobs.
#    -> runs/mtplx-final-<tag>/, runs/mtplx-hermes-final-<tag>/
# 3. Screens (Phase 3 design): all 12 cells + anchors for mtplx-dflash and mtplx-mtp. OpenClaw, then Hermes.
#    -> runs/mtplx-screen-<tag>/, runs/mtplx-hermes-screen-<tag>/
# 4. Always (EXIT trap): ops.sh up. No new step starts after STOP_AT (default 08:00); then it restores and stops.
# Progress: runs/mtplx-night-<tag>.log. A file runs/mtplx-night-<tag>.done marks the end.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
export TMPDIR="$(getconf DARWIN_USER_TEMP_DIR)"
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
TAG="${1:-$(date +%Y%m%d)}"
LOG="runs/mtplx-night-$TAG.log"; DONE="runs/mtplx-night-$TAG.done"
STOP_HHMM="${STOP_AT:-08:00}"   # no new step after this clock time (next occurrence); override with STOP_AT=HH:MM
STOP_AT=$(date -j -f '%H:%M' "$STOP_HHMM" +%s); [ "$STOP_AT" -le "$(date +%s)" ] && STOP_AT=$(date -j -v+1d -f '%H:%M' "$STOP_HHMM" +%s)
CELLS=c1-warm-thinkon,c2-warm-thinkon,c4-warm-thinkon
MODEL_OMLX=Qwen4-35B-A3B-oQ4e-mtp
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
late() { [ "$(date +%s)" -ge "$STOP_AT" ]; }
free_port() {
  local pids; pids="$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)"; [ -z "$pids" ] && return 0
  kill $pids 2>/dev/null
  for _ in $(seq 1 45); do lsof -tiTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1 || return 0; sleep 2; done
  kill -9 $(lsof -tiTCP:"$1" -sTCP:LISTEN) 2>/dev/null; sleep 3
}
restore() {
  trap - EXIT INT TERM
  say "== restore"
  free_port 8003
  ./ops.sh up >>"$LOG" 2>&1
  say "restored: $(./ops.sh status | tr '\n' ';')"
  date '+%F %T' >"$DONE"
}

start_server() {  # server-name runtime -> sets URL MODEL SLOG; returns 1 on failure
  local srv=$1 rt=$2 ok=0
  case "$rt" in
    mtplx-dflash) ./start_mtplx.sh "$srv" block-drafter >>"$LOG" 2>&1 && ok=1 ;;
    mtplx-mtp)    ./start_mtplx.sh "$srv" mtp >>"$LOG" 2>&1 && ok=1 ;;
    mtplx-off)    ./start_mtplx.sh "$srv" off >>"$LOG" 2>&1 && ok=1 ;;
    omlx-mtp-on)  ./start_omlx.sh "$srv" true >>"$LOG" 2>&1 && ok=1 ;;
  esac
  [ $ok = 1 ] || { say "ERROR: server $srv ($rt) failed to start"; free_port 8003; return 1; }
  URL=http://127.0.0.1:8003/v1; SLOG="runs/servers/$srv/server.log"
  if [ "$rt" = omlx-mtp-on ]; then MODEL=$MODEL_OMLX; else MODEL="$(cat "runs/servers/$srv/served_model.txt")"; fi
}
stop_server() {  # server-name: keep MTPLX's own status for the record, then stop
  curl -s -m 10 http://127.0.0.1:8003/health >"runs/servers/$1/health-end.json" 2>/dev/null || true
  free_port 8003
}

final() {  # run-id jobs
  local run=$1 jobs=$2
  say "== repetitions $run ($jobs)"
  for r in "1 mtplx-dflash mtplx-mtp mtplx-off omlx-mtp-on" "2 mtplx-mtp mtplx-off omlx-mtp-on mtplx-dflash" \
           "3 mtplx-off omlx-mtp-on mtplx-dflash mtplx-mtp"; do
    set -- $r; local rep=$1; shift
    for rt in "$@"; do
      late && { say "$STOP_HHMM reached: skipping the rest"; return 1; }
      local srv="$(basename "$run")-r$rep-$rt"
      say "r$rep: $rt"
      start_server "$srv" "$rt" || continue
      python3 -I run_cells.py --label "$rt" --base-url "$URL" --model "$MODEL" --run-id "$run/r$rep" \
        --server-log "$SLOG" --jobs "$jobs" --only $CELLS --seed $((20261210 + rep)) --turn-salt "final-r$rep" \
        >/dev/null 2>&1
      tail -n +2 "runs/$run/r$rep/$rt.window.log" | grep -E "done in|FAILED" | sed "s/^/    /" >>"$LOG"
      stop_server "$srv"
    done
  done
}

screen() {  # run-id jobs runtime...
  local run=$1 jobs=$2; shift 2
  for rt in "$@"; do
    late && { say "$STOP_HHMM reached: skipping the rest"; return 1; }
    local srv="$(basename "$run")-$rt"
    say "== screen $run: $rt ($jobs)"
    start_server "$srv" "$rt" || continue
    python3 -I run_cells.py --label "$rt" --base-url "$URL" --model "$MODEL" --run-id "$run" \
      --server-log "$SLOG" --jobs "$jobs" >/dev/null 2>&1
    grep -cE "done in" "runs/$run/$rt.window.log" | sed "s/^/    cells done: /" >>"$LOG"
    grep -E "FAILED" "runs/$run/$rt.window.log" | sed "s/^/    /" >>"$LOG"
    stop_server "$srv"
  done
}

trap restore EXIT
trap 'exit 1' INT TERM   # a stop signal exits, and the EXIT trap restores production
caffeinate -dimsu -w $$ &
say "== MTPLX night $TAG start (no new step after $(date -r "$STOP_AT" '+%F %T'))"
./ops.sh down 10 >>"$LOG" 2>&1
free_port 8003
final "mtplx-final-$TAG" private/jobs.json \
  && final "mtplx-hermes-final-$TAG" private/jobs-hermes.json \
  && screen "mtplx-screen-$TAG" private/jobs.json mtplx-dflash mtplx-mtp \
  && screen "mtplx-hermes-screen-$TAG" private/jobs-hermes.json mtplx-dflash mtplx-mtp
say "== MTPLX night $TAG: steps finished"
restore
