#!/bin/bash
# Take production down for a test window and bring it back.
#
#   ops/ops.sh down [hours]      suspend the OpenClaw gateway (drains active work first), stop the
#                            Hermes gateway, wait for prod oMLX to go idle, stop prod oMLX, quit
#                            Ollama.app (its server on :11434 could load a model mid-run), and arm
#                            the watchdog (default 5 h)
#   ops/ops.sh up                stop test servers (:8003, Ollama :11435), restore prod oMLX (:8002),
#                            restart Ollama.app and the Hermes gateway if `down` stopped them, resume OpenClaw
#   ops/ops.sh status            show what is running
#   ops/ops.sh renew             re-issue the OpenClaw suspension lease (the renewer calls this)
#   ops/ops.sh watchdog <hours>  detached safety net: runs `up --force` at the deadline unless `up` already ran
#   ops/ops.sh hold | release    hold: plain `up` does nothing (keeps production down between back-to-back
#                            notebooks); release: undo. The watchdog's `up --force` ignores the hold.
#
# State (suspension id, watchdog marker) lives in runs/ops/. Nothing here edits any config.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the qwen4/ folder
ST="$HERE/runs/ops"; mkdir -p "$ST"
LOG="$ST/ops.log"
U="gui/$(id -u)"            # prod oMLX lives in the GUI domain
HU="user/$(id -u)"          # the Hermes gateway runs in the user (Background) domain
PROD_LABEL=com.homelab.omlx;    PROD_PLIST="$HOME/Library/LaunchAgents/$PROD_LABEL.plist"
HERMES_LABEL=ai.hermes.gateway; HERMES_PLIST="$HOME/Library/LaunchAgents/$HERMES_LABEL.plist"
PROD_LOG="$(plutil -extract StandardErrorPath raw "$PROD_PLIST" 2>/dev/null)"  # follows whichever prod build the plist runs
RT="$HOME/.openclaw/runtime/current"
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
oc() { (cd /tmp && NO_COLOR=1 "$RT/bin/bun" "$RT/lib/node_modules/openclaw/openclaw.mjs" "$@"); }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
loaded() { launchctl print "$1" >/dev/null 2>&1; }  # arg: domain/label
hermes_domain() {  # the launchd domain the Hermes gateway is loaded in, if any: the hermes CLI can
  for d in "$HU" "$U"; do loaded "$d/$HERMES_LABEL" && { echo "$d"; return 0; }; done; return 1  # re-register it under gui/
}
prod_healthy() { curl -s -m 5 http://127.0.0.1:8002/v1/models | grep -q '"id"'; }

ollama_app_running() { pgrep -x Ollama >/dev/null; }  # the app; its server is a child process
port_free() { [ -z "$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)" ]; }

stop_port() {  # kill whatever listens on a port (test servers only: 8003 oMLX/MTPLX, 11435 Ollama)
  local pids; pids="$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)"
  [ -z "$pids" ] && return 0
  log "stopping listener on :$1 (pids: $(echo $pids))"; kill $pids 2>/dev/null
  for _ in $(seq 1 45); do [ -z "$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)" ] && return 0; sleep 2; done
  kill -9 $(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null) 2>/dev/null; sleep 3
}

suspend_once() {  # args: request-id wait-seconds; records the suspension id and expiry
  local out sid
  out="$(oc gateway suspend --request-id "$1" --wait "$2" --timeout $(( ($2 + 30) * 1000 )) --json 2>&1)"
  echo "$out" >"$ST/openclaw-suspend.json"
  sid="$(echo "$out" | python3 -I -c 'import json,sys,time
t=sys.stdin.read(); i=t.find("{")
try: d=json.loads(t[i:])
except Exception: d={}
e=d.get("expiresAtMs")
open(sys.argv[1],"w").write(time.strftime("%T", time.localtime(e/1000)) if e else "?")
print(d.get("suspensionId") or "")' "$ST/openclaw-expires")"
  [ -n "$sid" ] && { grep -qx "$sid" "$ST/openclaw-suspension-ids" 2>/dev/null || echo "$sid" >>"$ST/openclaw-suspension-ids"; return 0; }
  return 1
}

case "${1:-status}" in
down)
  if [ -f "$ST/window-open" ] && [ -s "$ST/openclaw-suspension-ids" ]; then
    log "== down (window already open: keeping the current OpenClaw suspension and its renewer)"
  else
  # The file holds this window's id: a watchdog or renewer from an earlier window, still in its sleep
  # when this one opens, sees a different id and exits instead of acting on this window.
  win="window-$(date +%s)-$$"; echo "$win" >"$ST/window-open"
  log "== down ($win)"
  # OpenClaw's suspension is a short lease (it lapsed after ~2 min on 2026-12-04), so a detached
  # renewer re-issues it with the same request id every 45 s while the window is open. Every
  # suspension id ever returned is recorded, and `up` resumes all of them.
  rid="bench-window-$(date +%s)"; echo "$rid" >"$ST/openclaw-request-id"; : >"$ST/openclaw-suspension-ids"
  suspend_once "$rid" 300 && log "OpenClaw gateway suspended ($(tail -1 "$ST/openclaw-suspension-ids"), expires $(cat "$ST/openclaw-expires"))" \
    || log "WARNING: OpenClaw suspend gave no id: $(head -c 300 "$ST/openclaw-suspend.json")"
  nohup bash -c "while [ \"\$(cat '$ST/window-open' 2>/dev/null)\" = '$win' ]; do sleep 45; [ \"\$(cat '$ST/window-open' 2>/dev/null)\" = '$win' ] && '$0' renew; done" >/dev/null 2>&1 &
  log "OpenClaw suspension renewer started (pid $!)"
  fi
  for _ in 1 2 3; do hd="$(hermes_domain)" || break; launchctl bootout "$hd/$HERMES_LABEL" 2>>"$LOG"; touch "$ST/hermes-stopped"; log "Hermes gateway stopped ($hd)"; sleep 1; done
  for _ in $(seq 1 20); do  # prod log quiet for 60 s = nothing in flight
    idle=$(( $(date +%s) - $(stat -f %m "$PROD_LOG" 2>/dev/null || echo 0) )); [ "$idle" -ge 60 ] && break
    log "prod oMLX busy (log written ${idle}s ago); waiting"; sleep 15
  done
  if loaded "$U/$PROD_LABEL"; then launchctl bootout "$U/$PROD_LABEL" 2>>"$LOG"; log "prod oMLX stopped"; fi
  # Ollama.app supervises its own `ollama serve` and would restart a killed server, so quit the app.
  if ollama_app_running; then
    touch "$ST/ollama-app-quit"; osascript -e 'quit app "Ollama"' 2>>"$LOG"
    for _ in $(seq 1 15); do port_free 11434 && break; sleep 2; done
    # It can refuse the AppleScript quit ("User canceled", -128; seen 2026-12-11 and 2026-12-13). A plain
    # SIGTERM to the app quits it and its server; `up` reopens it as for an AppleScript quit.
    if ! port_free 11434 && ollama_app_running; then
      log "Ollama.app refused the AppleScript quit; sending it SIGTERM"; pkill -TERM -x Ollama
      for _ in $(seq 1 15); do port_free 11434 && break; sleep 1; done
    fi
    port_free 11434 && log "Ollama.app quit (:11434 free)" \
      || log "WARNING: Ollama.app didn't quit (it can refuse an AppleScript quit): quit it from its menu bar icon; bench Server.start refuses to start while :11434 listens"
  fi
  "$0" watchdog "${2:-5}"
  sleep 10; "$0" status ;;
up)
  if [ -f "$ST/hold" ] && [ "${2:-}" != --force ]; then
    log "== up skipped: production is held down (ops/ops.sh release, then up)"; exit 0
  fi
  log "== up"
  stop_port 8003; stop_port 11435
  if [ -f "$ST/ollama-app-quit" ]; then  # only reopen it if `down` quit it
    open -g -a Ollama 2>>"$LOG"; rm -f "$ST/ollama-app-quit"
    for _ in $(seq 1 15); do port_free 11434 || break; sleep 2; done
    port_free 11434 && log "WARNING: Ollama.app reopened, but :11434 not listening yet" || log "Ollama.app reopened (:11434)"
  fi
  loaded "$U/$PROD_LABEL" || { launchctl bootstrap "$U" "$PROD_PLIST" 2>>"$LOG"; log "prod oMLX bootstrapped"; }
  for _ in $(seq 1 60); do prod_healthy && break; sleep 5; done
  prod_healthy && log "prod oMLX healthy on :8002" || log "ERROR: prod oMLX not healthy after 5 min"
  if [ -f "$ST/hermes-stopped" ]; then  # only restart it if `down` stopped it
    hermes_domain >/dev/null || { launchctl bootstrap "$HU" "$HERMES_PLIST" 2>>"$LOG"; log "Hermes gateway started"; }
    rm -f "$ST/hermes-stopped"
  else
    log "Hermes gateway left as it was (down didn't stop it)"
  fi
  rm -f "$ST/window-open"   # stops the renewer before we resume
  if [ -s "$ST/openclaw-suspension-ids" ]; then
    ok=1
    for sid in $(sort -u "$ST/openclaw-suspension-ids"); do
      oc gateway resume "$sid" --json >>"$LOG" 2>&1 || ok=0
    done
    [ $ok = 1 ] && { log "OpenClaw gateway resumed ($(sort -u "$ST/openclaw-suspension-ids" | wc -l | tr -d ' ') suspension id(s))"; : >"$ST/openclaw-suspension-ids"; } \
      || log "ERROR: OpenClaw resume failed for at least one id"
  fi
  rm -f "$ST/window-open"; "$0" status ;;
renew)  # called by the renewer started in `down`
  rid="$(cat "$ST/openclaw-request-id" 2>/dev/null)"; [ -z "$rid" ] && exit 0
  suspend_once "$rid" 0 && echo "$(date '+%F %T') renewed OpenClaw suspension ($(tail -1 "$ST/openclaw-suspension-ids"), expires $(cat "$ST/openclaw-expires"))" >>"$ST/renew.log" \
    || log "WARNING: OpenClaw suspension renewal failed: $(head -c 200 "$ST/openclaw-suspend.json")" ;;
watchdog)
  hours="${2:-4}"; deadline=$(( $(date +%s) + hours * 3600 ))
  # Bound to the window open now: on 2026-12-13 a smoke window's watchdog outlived its window, saw the
  # next window's file and restored production 1.6 h into the full run.
  win="$(cat "$ST/window-open" 2>/dev/null)"
  [ -z "$win" ] && { log "watchdog not armed: no window is open"; exit 0; }
  echo "$deadline" >"$ST/watchdog-deadline"
  same="[ \"\$(cat '$ST/window-open' 2>/dev/null)\" = '$win' ]"
  nohup bash -c "while [ \$(date +%s) -lt $deadline ]; do sleep 60; $same || exit 0; done
    $same && { echo \"\$(date '+%F %T') watchdog deadline reached for $win: restoring\" >>'$LOG'; '$0' up --force; }" \
    >/dev/null 2>&1 &
  log "watchdog armed for $win: restores prod at $(date -r $deadline '+%F %T') unless 'up' runs first (pid $!)" ;;
hold)    touch "$ST/hold"; log "== hold: plain 'up' does nothing until 'release'" ;;
release) rm -f "$ST/hold"; log "== release: 'up' restores production again" ;;
status)
  echo "prod oMLX   : $(loaded $U/$PROD_LABEL && echo loaded || echo stopped), $(prod_healthy && echo 'healthy on :8002' || echo 'no answer on :8002')"
  echo "Hermes gw   : $(hd="$(hermes_domain)" && echo "running ($hd)" || echo stopped)"
  echo "OpenClaw gw : $([ -s "$ST/openclaw-suspension-ids" ] && echo "suspended by ops.sh (lease expires $(cat "$ST/openclaw-expires" 2>/dev/null))" || echo 'not suspended by ops.sh')"
  echo "test :8003  : $(lsof -tiTCP:8003 -sTCP:LISTEN >/dev/null 2>&1 && echo listening || echo free)"
  echo "Ollama.app  : $(ollama_app_running && echo running || echo 'not running'), :11434 $(port_free 11434 && echo free || echo listening)$([ -f "$ST/ollama-app-quit" ] && echo ' (quit by ops.sh)')"
  echo "test :11435 : $(port_free 11435 && echo free || echo listening)"
  [ -f "$ST/hold" ] && echo "hold        : ON (plain 'up' does nothing)"
  [ -f "$ST/window-open" ] && echo "window      : OPEN (watchdog deadline $( [ -f "$ST/watchdog-deadline" ] && date -r "$(cat "$ST/watchdog-deadline")" '+%T' || echo none))"; true
  ;;
*) echo "usage: $0 down|up [--force]|status|watchdog <hours>|hold|release"; exit 2 ;;
esac
