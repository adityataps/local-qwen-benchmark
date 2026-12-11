#!/bin/bash
# Start an oMLX 0.8.5 test server for Qwen4 on :8003 with MTP on or off.
#
#   harness/start_omlx.sh omlx-mtp-off false
#   harness/start_omlx.sh omlx-mtp-on  true
#
# Fresh state + paged-cache dirs per label (runs/servers/<label>/), n-gram (PLE) table resident,
# 64K context, up to 4 concurrent requests. Thinking is NOT fixed in the model settings: each
# request picks it with reasoning_effort. Prints the server log path, which bench.py parses for MTP stats.
set -eu
LABEL="$1"; MTP="$2"
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the qwen4/ folder
N="$HOME/.local/share/llm-serving-trial/omlx-085"
MODEL=Qwen4-35B-A3B-oQ4e-mtp
W="$HERE/runs/servers/$LABEL"
PORT=8003
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin" HF_HUB_DISABLE_TELEMETRY=1
export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"

if lsof -tiTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then echo "port $PORT busy"; exit 1; fi
[ -e "$W/cache" ] && { echo "$W already used; pick a new label or remove it"; exit 1; }
mkdir -p "$W/models" "$W/state" "$W/cache"
ln -sfn "$N/models/$MODEL" "$W/models/$MODEL"
cat >"$W/state/model_settings.json" <<EOF
{"version": 2, "models": {"$MODEL": {"max_context_window": 65536, "max_tokens": 16384,
  "trust_remote_code": true, "qwen4_ple_ssd_offload": false, "mtp_enabled": $MTP, "is_default": true}}}
EOF
nohup "$N/venv/bin/omlx" serve --model-dir "$W/models" --base-path "$W/state" \
  --host 127.0.0.1 --port $PORT --max-concurrent-requests 4 --no-hf-cache --headless \
  --paged-ssd-cache-dir "$W/cache" --paged-ssd-cache-max-size 50GB --hot-cache-max-size 4GB \
  >"$W/server.log" 2>&1 &
echo "$!" >"$W/server.pid"
for _ in $(seq 1 180); do curl -s -m 3 http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 5; done
probe=$(curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 37*43? Reply with only the number.\"}],\"max_tokens\":32,\"temperature\":0,\"reasoning_effort\":\"off\"}")
echo "$probe" | grep -q 1591 && echo "load check passed" || { echo "load check FAILED: $(echo "$probe" | head -c 400)"; exit 1; }
grep -E "Lightning MTP enabled|PLE mode|PLE forced|Model load failed|Traceback" "$W/server.log" | head -5 || true
echo "server log: $W/server.log"
