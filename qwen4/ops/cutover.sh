#!/bin/bash
# Production cutover: prod oMLX (:8002, launchd com.homelab.omlx) from 0.8.4 + Qwen3.8-Flash-Next to
# oMLX 0.8.5 + Qwen4-35B-A3B-oQ4e-mtp with MTP on, the winner of Phases 3-5. Hermes and OpenClaw keep
# their provider names (omlx-macstudio) and settings; only the model id changes.
#
#   ops/cutover.sh apply      back up, prepare omlx-085/prod, take prod down, swap the plist, update the
#                         agent configs, bring prod back up, verify
#   ops/cutover.sh rollback   restore the newest backup (plist + agent configs) and restart on 0.8.4
#
# Backups: ~/.local/share/llm-serving-trial/cutover-backups/<timestamp>/ . The 0.8.4 install, its
# model and its cache are left untouched, so rollback is just the plist and the configs.
# Applied 2026-12-05 13:07. The first run stopped at the OpenClaw step (its config writes go through
# the gateway, which refuses while suspended); it was finished by hand with `ops.sh up` and the same
# batch. The OpenClaw step now runs after `up`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the qwen4/ folder; cd "$HERE"
T="$HOME/.local/share/llm-serving-trial"
OLD_MODEL=Qwen3.8-Flash-Next-oQ4e-mtp
NEW_MODEL=Qwen4-35B-A3B-oQ4e-mtp
NEW="$T/omlx-085"; P="$NEW/prod"
PLIST="$HOME/Library/LaunchAgents/com.homelab.omlx.plist"
HCFGS=("$HOME/.hermes/config.yaml" "$HOME/.hermes/profiles/reviewer/config.yaml")
OCCFG="$HOME/.openclaw/openclaw.json"
BK="$T/cutover-backups"
log() { echo "$(date '+%F %T') cutover: $*" | tee -a runs/ops/ops.log; }

verify() {
  curl -s -m 5 http://127.0.0.1:8002/v1/models | grep -q "\"$1\"" && log "prod serves $1" || { log "ERROR: prod does not list $1"; return 1; }
  local r; r=$(curl -s -m 300 http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 37*43? Reply with only the number.\"}],\"max_tokens\":32,\"temperature\":0,\"reasoning_effort\":\"off\"}")
  echo "$r" | grep -q 1591 && log "prod answers correctly (37*43 = 1591)" || { log "ERROR: prod check failed: $(echo "$r" | head -c 300)"; return 1; }
  log "Hermes model: $(hermes config get model.default 2>/dev/null)"
  log "OpenClaw model: $(cd /tmp && openclaw config get agents.defaults.model.primary 2>/dev/null | tail -1)"
}

oc_switch() {  # from-model to-model display-name backup-dir: point OpenClaw's omlx-macstudio model at to-model
  cat >"$4/openclaw-batch-$2.json" <<EOF
[
 {"path": "agents.defaults.model.primary", "value": "omlx-macstudio/$2"},
 {"path": "models.providers.omlx-macstudio.models[0].id", "value": "$2"},
 {"path": "models.providers.omlx-macstudio.models[0].name", "value": "$3"},
 {"path": "agents.entries.main.models[\"omlx-macstudio/$2\"]", "value": {"agentRuntime": {"id": "openclaw"}}}
]
EOF
  (cd /tmp && openclaw config set --batch-file "$4/openclaw-batch-$2.json" >/dev/null 2>&1 \
     && openclaw config unset "agents.entries.main.models[\"omlx-macstudio/$1\"]" >/dev/null 2>&1)
  local now; now="$(cd /tmp && openclaw config get agents.defaults.model.primary 2>/dev/null | tail -1)"
  [ "$now" = "omlx-macstudio/$2" ] && log "OpenClaw config now uses $2" || { log "ERROR: OpenClaw config still says $now"; return 1; }
}

case "${1:-}" in
apply)
  ts=$(date +%Y%m%dT%H%M%S); b="$BK/$ts"; mkdir -p "$b"
  cp -p "$PLIST" "$b/com.homelab.omlx.plist"
  cp -p "$OCCFG" "$b/openclaw.json"
  for c in "${HCFGS[@]}"; do n=$(echo "$c" | sed "s|$HOME/||; s|/|__|g"); cp -p "$c" "$b/$n"; done
  log "backups in $b"

  mkdir -p "$P/models" "$P/state" "$P/cache" "$P/logs"
  ln -sfn "$NEW/models/$NEW_MODEL" "$P/models/$NEW_MODEL"
  cat >"$P/state/model_settings.json" <<EOF
{"version": 2, "models": {"$NEW_MODEL": {"max_context_window": 65536, "max_tokens": 16384,
  "trust_remote_code": true, "qwen4_ple_ssd_offload": false, "mtp_enabled": true,
  "is_default": true, "is_pinned": true}}}
EOF
  log "prepared $P (Qwen4, MTP on, 64K context, same settings as the Phase 3-5 test server)"

  ops/ops.sh down 2
  sed -e "s|$T/omlx-084/venv/bin/omlx|$NEW/venv/bin/omlx|" -e "s|$T/omlx-084/prod|$P|g" "$b/com.homelab.omlx.plist" >"$PLIST"
  plutil -lint "$PLIST" >/dev/null
  log "plist now runs oMLX 0.8.5 from $P"

  for c in "${HCFGS[@]}"; do sed -i '' "s/$OLD_MODEL/$NEW_MODEL/g" "$c"; done
  log "Hermes configs: $OLD_MODEL -> $NEW_MODEL (default and reviewer profiles)"

  ops/ops.sh up
  # OpenClaw writes config through its gateway, which refuses while suspended: apply after `up`
  oc_switch "$OLD_MODEL" "$NEW_MODEL" "Qwen4 35B-A3B oQ4e-mtp (oMLX, Mac Studio)" "$b"
  verify "$NEW_MODEL" ;;
rollback)
  b="$BK/$(ls "$BK" | sort | tail -1)"; log "rolling back from $b"
  ops/ops.sh down 2
  cp -p "$b/com.homelab.omlx.plist" "$PLIST"
  for c in "${HCFGS[@]}"; do n=$(echo "$c" | sed "s|$HOME/||; s|/|__|g"); cp -p "$b/$n" "$c"; done
  ops/ops.sh up
  oc_switch "$NEW_MODEL" "$OLD_MODEL" "Qwen 3.8 Flash Next oQ4e-mtp (oMLX, Mac Studio)" "$b"
  verify "$OLD_MODEL" ;;
*) echo "usage: $0 apply|rollback"; exit 2 ;;
esac
