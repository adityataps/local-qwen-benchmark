#!/bin/bash
# Take production down for a test window and bring it back.
#
#   ops.sh down              suspend the OpenClaw gateway (drains active work first), stop the
#                            Hermes gateway, wait for prod oMLX to go idle, stop prod oMLX
#   ops.sh up                stop test servers, restore prod oMLX (:8002), Hermes, resume OpenClaw
#   ops.sh status            show what is running
#   ops.sh watchdog <hours>  detached safety net: runs `up` at the deadline unless `up` already ran
#
# State (suspension id, watchdog marker) lives in runs/ops/. Nothing here edits any config.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ST="$HERE/runs/ops"; mkdir -p "$ST"
LOG="$ST/ops.log"
U="gui/$(id -u)"            # prod oMLX lives in the GUI domain
HU="user/$(id -u)"          # the Hermes gateway runs in the user (Background) domain
PROD_LABEL=com.homelab.omlx;    PROD_PLIST="$HOME/Library/LaunchAgents/$PROD_LABEL.plist"
HERMES_LABEL=ai.hermes.gateway; HERMES_PLIST="$HOME/Library/LaunchAgents/$HERMES_LABEL.plist"
PROD_LOG="$HOME/.local/share/llm-serving-trial/omlx-084/prod/logs/server.err.log"
RT="$HOME/.openclaw/runtime/current"
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
oc() { (cd /tmp && NO_COLOR=1 "$RT/bin/bun" "$RT/lib/node_modules/openclaw/openclaw.mjs" "$@"); }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
loaded() { launchctl print "$1" >/dev/null 2>&1; }  # arg: domain/label
prod_healthy() { curl -s -m 5 http://127.0.0.1:8002/v1/models | grep -q '"id"'; }

stop_port() {  # kill whatever listens on a port (test servers only: 8003 oMLX, 11434 Ollama)
  local pids; pids="$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)"
  [ -z "$pids" ] && return 0
  log "stopping listener on :$1 (pids: $(echo $pids))"; kill $pids 2>/dev/null
  for _ in $(seq 1 45); do [ -z "$(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null)" ] && return 0; sleep 2; done
  kill -9 $(lsof -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null) 2>/dev/null; sleep 3
}

case "${1:-status}" in
down)
  touch "$ST/window-open"
  log "== down"
  out="$(oc gateway suspend --wait 300 --timeout 330000 --json 2>&1)"
  echo "$out" >"$ST/openclaw-suspend.json"
  sid="$(echo "$out" | python3 -I -c 'import json,sys
t=sys.stdin.read(); i=t.find("{")
try: d=json.loads(t[i:])
except Exception: d={}
print(d.get("suspensionId") or d.get("id") or (d.get("result") or {}).get("suspensionId") or "")')"
  if [ -n "$sid" ]; then echo "$sid" >"$ST/openclaw-suspension-id"; log "OpenClaw gateway suspended ($sid)"
  else log "WARNING: OpenClaw suspend gave no id: $(echo "$out" | head -c 300)"; fi
  if loaded "$HU/$HERMES_LABEL"; then launchctl bootout "$HU/$HERMES_LABEL" 2>>"$LOG"; log "Hermes gateway stopped"; fi
  for _ in $(seq 1 20); do  # prod log quiet for 60 s = nothing in flight
    idle=$(( $(date +%s) - $(stat -f %m "$PROD_LOG") )); [ "$idle" -ge 60 ] && break
    log "prod oMLX busy (log written ${idle}s ago); waiting"; sleep 15
  done
  if loaded "$U/$PROD_LABEL"; then launchctl bootout "$U/$PROD_LABEL" 2>>"$LOG"; log "prod oMLX stopped"; fi
  sleep 10; "$0" status ;;
up)
  log "== up"
  stop_port 8003; stop_port 11434
  loaded "$U/$PROD_LABEL" || { launchctl bootstrap "$U" "$PROD_PLIST" 2>>"$LOG"; log "prod oMLX bootstrapped"; }
  for _ in $(seq 1 60); do prod_healthy && break; sleep 5; done
  prod_healthy && log "prod oMLX healthy on :8002" || log "ERROR: prod oMLX not healthy after 5 min"
  loaded "$HU/$HERMES_LABEL" || { launchctl bootstrap "$HU" "$HERMES_PLIST" 2>>"$LOG"; log "Hermes gateway started"; }
  if [ -s "$ST/openclaw-suspension-id" ]; then
    oc gateway resume "$(cat "$ST/openclaw-suspension-id")" --json >>"$LOG" 2>&1 \
      && { log "OpenClaw gateway resumed"; rm -f "$ST/openclaw-suspension-id"; } || log "ERROR: OpenClaw resume failed"
  fi
  rm -f "$ST/window-open"; "$0" status ;;
watchdog)
  hours="${2:-4}"; deadline=$(( $(date +%s) + hours * 3600 ))
  echo "$deadline" >"$ST/watchdog-deadline"
  nohup bash -c "while [ \$(date +%s) -lt $deadline ]; do sleep 60; [ -f '$ST/window-open' ] || exit 0; done
    [ -f '$ST/window-open' ] && { echo \"\$(date '+%F %T') watchdog deadline reached: restoring\" >>'$LOG'; '$0' up; }" \
    >/dev/null 2>&1 &
  log "watchdog armed: restores prod at $(date -r $deadline '+%F %T') unless 'up' runs first (pid $!)" ;;
status)
  echo "prod oMLX   : $(loaded $U/$PROD_LABEL && echo loaded || echo stopped), $(prod_healthy && echo 'healthy on :8002' || echo 'no answer on :8002')"
  echo "Hermes gw   : $(loaded $HU/$HERMES_LABEL && echo running || echo stopped)"
  echo "OpenClaw gw : $([ -s "$ST/openclaw-suspension-id" ] && echo "suspended ($(cat "$ST/openclaw-suspension-id"))" || echo 'not suspended by ops.sh')"
  echo "test :8003  : $(lsof -tiTCP:8003 -sTCP:LISTEN >/dev/null 2>&1 && echo listening || echo free)"
  echo "ollama      : $(lsof -tiTCP:11434 -sTCP:LISTEN >/dev/null 2>&1 && echo listening || echo free)"
  [ -f "$ST/window-open" ] && echo "window      : OPEN (watchdog deadline $( [ -f "$ST/watchdog-deadline" ] && date -r "$(cat "$ST/watchdog-deadline")" '+%T' || echo none))"; true
  ;;
*) echo "usage: $0 down|up|status|watchdog <hours>"; exit 2 ;;
esac
