#!/bin/bash
# Start an MTPLX 3.0 test server for Qwen4 on :8003 with a chosen speculation mode.
#
#   harness/start_mtplx.sh <label> <speculation>      speculation: block-drafter | mtp | off
#   harness/start_mtplx.sh mtplx-dflash block-drafter  (v3's default on this Mac: lossless DFlash2 block drafting)
#   harness/start_mtplx.sh mtplx-mtp    mtp            (built-in MTP head)
#   harness/start_mtplx.sh mtplx-off    off            (target-only autoregressive decoding)
#
# Same envelope as harness/start_omlx.sh: 64K context and a fresh server per label, with its own SSD
# SessionBank directory (like harness/start_omlx.sh's per-server paged SSD cache), so no prefix cache carries
# over between servers. Everything else is MTPLX's out-of-the-box default, the same one `mtplx start
# hermes` uses: lossless (no S-Mode), the n-gram table streamed from SSD, and the SERIAL scheduler,
# which runs one request at a time and queues the rest (v3's public modes are serial, ar_batch and
# hyper; none batches speculative decoding). Thinking is NOT fixed here: each request picks it with
# reasoning_effort.
# Prints the server log path, which bench.py parses for MTP stats when it can.
set -eu
LABEL="$1"; SPEC="$2"
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the qwen4/ folder
V="$HOME/.local/share/llm-serving-trial/mtplx-v3"
MODEL_DIR="$V/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
MODEL_ID=Qwen4-35B-A3B-MTPLX
W="$HERE/runs/servers/$LABEL"
PORT=8003
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin" HF_HUB_DISABLE_TELEMETRY=1
export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"

case "$SPEC" in block-drafter|mtp|off) ;; *) echo "speculation must be block-drafter, mtp or off"; exit 2;; esac
if lsof -tiTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then echo "port $PORT busy"; exit 1; fi
[ -e "$W/server.log" ] && { echo "$W already used; pick a new label or remove it"; exit 1; }
mkdir -p "$W"

ARGS=(serve --model "$MODEL_DIR" --host 127.0.0.1 --port $PORT --no-auth --yes
  --speculation "$SPEC" --context-window 65536 --ssd-session-cache on --ssd-session-cache-dir "$W/session-bank")
[ "$SPEC" = off ] && ARGS+=(--no-mtp)
echo "$V/venv/bin/mtplx ${ARGS[*]}" >"$W/command.txt"
"$V/venv/bin/mtplx" --version >"$W/version.txt" 2>&1 || true
nohup "$V/venv/bin/mtplx" "${ARGS[@]}" >"$W/server.log" 2>&1 &
echo "$!" >"$W/server.pid"
for _ in $(seq 1 180); do curl -s -m 3 http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 5; done
curl -s -m 10 http://127.0.0.1:$PORT/v1/models >"$W/models.json" || true
SERVED=$(python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['data'][0]['id'])" "$W/models.json" 2>/dev/null || echo "$MODEL_ID")
echo "$SERVED" >"$W/served_model.txt"
probe=$(curl -s -m 600 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 37*43? Reply with only the number.\"}],\"max_tokens\":32,\"temperature\":0,\"reasoning_effort\":\"off\"}")
echo "$probe" | grep -q 1591 && echo "load check passed" || { echo "load check FAILED: $(echo "$probe" | head -c 400)"; exit 1; }
curl -s -m 10 http://127.0.0.1:$PORT/health >"$W/health.json" || true
echo "served model: $SERVED"
echo "server log: $W/server.log"
