#!/bin/bash
# Follow-up window for a full rerun (windows/full_rerun.sh) that hit its cutoff. In order:
#   1. Phase 5 on oMLX MTP on, as on 2026-12-05 (skipped if the full rerun finished it) -> runs/phase5/p5-<tag>/
#   2. Phase 5 on MTPLX with its MTP head (new: tool calling and task scores on the MTPLX pack)
#                                                                                        -> runs/phase5/p5-<tag>-mtplx-mtp/
#   3. The Hermes repetitions the full rerun didn't get to (same rotation, seeds and salts)
#                                                                                        -> runs/hermes-final-<tag>/
#
#   [MAX_HOURS=n] nohup windows/rerun_followup.sh <tag> >/dev/null 2>&1 &   (default: no time limit)
#   DRY=1 windows/rerun_followup.sh <tag>        print what would run, touch nothing
#
# Uses full_rerun.sh's functions (sourced; none of its steps run). A step or repetition is done when its
# log says "finished"; an unfinished one is moved to runs/incomplete/<time>-<name>/ and run again.
# With MAX_HOURS, no new step starts MAX_HOURS after the start. ops.sh's watchdog restores production an hour
# after that (24 h without MAX_HOURS) if this script dies. Production stays down until every step has run.
# To keep it down across the handoff from full_rerun.sh, run `ops/ops.sh hold` before the full rerun ends:
# its restore then leaves production down, and this script's restore releases the hold.
# Refuses to start while runs/full-rerun-<tag>.done is missing (the full rerun still owns the window).
# Progress: runs/followup-<tag>.log; runs/followup-<tag>.done marks the end.
set -u
TAG="${1:?usage: windows/rerun_followup.sh <tag>}"
FULL_RERUN_LIB=1 source "$(dirname "${BASH_SOURCE[0]}")/full_rerun.sh" "$TAG"   # also cd's to qwen4/
LOG="runs/followup-$TAG.log"; DONE="runs/followup-$TAG.done"
MAX_HOURS="${MAX_HOURS:-0}"   # 0: no time limit (can_go still stops on low disk)
if [ "$MAX_HOURS" -gt 0 ]; then WATCH_HOURS=$((MAX_HOURS + 1)); STOP_AT=$(( $(date +%s) + MAX_HOURS * 3600 ))
else WATCH_HOURS=24; STOP_AT=$(( $(date +%s) + 3650 * 86400 )); fi
STOP_HHMM="$(date -r "$STOP_AT" '+%H:%M')"
DRY="${DRY:-}"

finished() { grep -q "== $2 *finished" "$1" 2>/dev/null; }   # log pattern-before-"finished"
set_aside() {  # name paths...: moves what an unfinished step left behind
  local keep="runs/incomplete/$(date +%Y%m%d-%H%M%S)-$1" p; shift
  for p in "$@"; do
    [ -e "$p" ] || continue
    mkdir -p "$keep"; mv "$p" "$keep/"; say "moved unfinished $p to $keep/"
  done
  return 0
}

p5_run() {  # run-id runtime: one Phase 5 window on one server
  local run=$1 rt=$2 srv="phase5-$1-$2"
  if finished "runs/phase5/$run/window.log" "phase5 $run:"; then say "phase 5 $run: already finished"; return 0; fi
  [ -n "$DRY" ] && { echo "would run: phase 5 $run on $rt"; return 0; }
  can_go "phase 5 $run" || return 1
  set_aside "$run" "runs/phase5/$run" "runs/servers/$srv"
  say "== phase 5 $run (Hermes + headless OpenClaw, 3 reps) on $rt"
  start_server "$srv" "$rt" || return 0
  mkdir -p "runs/phase5/$run"
  python3 -I phase5/run_phase5.py --run-id "$run" --reps 3 --agents hermes,openclaw --model "$MODEL" \
    --server-log "$SLOG" >>"runs/phase5/$run/window.log" 2>&1
  tail -3 "runs/phase5/$run/window.log" | sed "s/^/    /" >>"$LOG"
  stop_server "$srv" "$rt"
}

finish_reps() {  # run-id jobs: the repetitions final_step didn't finish, in final_step's order
  local run=$1 jobs=$2 n=${#FINAL_RT[@]} rep i rt d srv
  for rep in 1 2 3; do
    for i in $(seq 0 $((n - 1))); do
      rt=${FINAL_RT[$(( (i + 2 * (rep - 1)) % n ))]}; d="runs/$run/r$rep"; srv="$run-r$rep-$rt"
      finished "$d/$rt.window.log" "$rt:" && continue
      [ -n "$DRY" ] && { echo "would run: $run r$rep $rt"; continue; }
      can_go "repetitions $run r$rep $rt" || return 1
      set_aside "$run-r$rep-$rt" "$d/$rt.window.log" "$d/$rt.plan.json" "$d/$rt"__* "runs/servers/$srv"
      say "== $run r$rep: $rt"
      start_server "$srv" "$rt" || continue
      python3 -I harness/run_cells.py --label "$rt" --base-url "$URL" --model "$MODEL" --run-id "$run/r$rep" \
        --jobs "$jobs" --only $CELLS --seed $((20261205 + rep)) --turn-salt "final-r$rep" ${EXTRA[@]+"${EXTRA[@]}"} >/dev/null 2>&1
      report "runs/$run/r$rep/$rt.window.log" 3
      stop_server "$srv" "$rt"
    done
  done
}

steps() {
  p5_run "p5-$TAG" omlx-mtp-on
  p5_run "p5-$TAG-mtplx-mtp" mtplx-mtp
  finish_reps "hermes-final-$TAG" private/jobs-hermes.json
}

restore() {  # full_rerun.sh's restore, releasing a hold first
  trap - EXIT
  say "== restore"
  free_port 8003; free_port 11434
  ops/ops.sh release >>"$LOG" 2>&1
  ops/ops.sh up >>"$LOG" 2>&1
  say "restored: $(ops/ops.sh status | tr '\n' ';')"
  date '+%F %T' >"$DONE"
}

[ "${FOLLOWUP_LIB:-}" = 1 ] && return 0
if [ -n "$DRY" ]; then say() { echo "$*"; }; steps; exit 0; fi
[ -f "runs/full-rerun-$TAG.done" ] || { echo "runs/full-rerun-$TAG.done is missing: the full rerun hasn't finished" >&2; exit 1; }
trap restore EXIT
trap 'exit 1' INT TERM   # a stop signal exits, and the EXIT trap restores production
caffeinate -dimsu -w $$ &
say "== follow-up $TAG start ($([ "$MAX_HOURS" -gt 0 ] && echo "no new step after $(date -r "$STOP_AT" '+%F %T')" || echo 'no time limit'); $(free_gb) GB free)"
ops/ops.sh down "$WATCH_HOURS" >>"$LOG" 2>&1
free_port 8003; free_port 11434
steps
say "== follow-up $TAG: steps finished"
