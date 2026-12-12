#!/bin/zsh
# Screenshot the dashboard once the queue reaches a fraction of its units, for the write-up.
#
#   ops/capture_dashboard.sh <attachments dir> <note path> [fraction=0.5] [url=http://127.0.0.1:8790]
#
# Waits (checking every 5 min) until units done / units total >= fraction, then saves PNGs at 2x with
# headless Google Chrome to "<attachments dir>/Qwen benchmark v2 - dashboard <view>.png", and writes a note
# at <note path> that embeds them by filename. Each capture takes a few seconds of CPU; Chrome isn't in
# the units' process sampling, so note the capture time when reading that moment's numbers.
# Log: runs/v2/capture_dashboard.log.
set -u
cd "${0:A:h}/.." || exit 1
att="$1"; note="$2"; frac="${3:-0.5}"; url="${4:-http://127.0.0.1:8790}"
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
profile="$(mktemp -d)"
log=runs/v2/capture_dashboard.log
say() { echo "$(date '+%F %T') $*" >>"$log"; }

progress() {  # prints "done total state", or nothing if the dashboard doesn't answer
  curl -sf "$url/api/queue" | python3 -c '
import json, sys
q = json.load(sys.stdin)["lines"]
print(sum(l["units_done"] for l in q), sum(l["units_total"] for l in q))' 2>/dev/null
}

say "waiting for $frac of the units"
while :; do
  read -r done total <<<"$(progress)"
  if [ -n "${total:-}" ] && python3 -c "import sys; sys.exit(0 if $done >= $frac * $total else 1)"; then
    break
  fi
  sleep 300
done
say "at $done/$total units: capturing"

shot() {  # shot <name> <width> <height> <scheme: 1 light, 0 dark> <query>
  "$chrome" --headless=new --disable-gpu --no-first-run --no-default-browser-check --user-data-dir="$profile" \
    --hide-scrollbars --force-device-scale-factor=2 --window-size="$2,$3" --virtual-time-budget=10000 \
    --blink-settings=preferredColorScheme="$4" --screenshot="$att/Qwen benchmark v2 - dashboard $1.png" \
    "$url/?$5" >/dev/null 2>&1 && say "saved $1" || say "FAILED $1"
}
shot "run status (light)" 1200 1000 1 "only=status"
shot "run status (dark)" 1200 1000 0 "only=status"
shot "decode speed by concurrency" 1200 720 1 "only=results&smoke=0&phase=decode&cell=c1-high&metric=decode_tps"
shot "decode total throughput by concurrency" 1200 720 1 "only=results&smoke=0&phase=decode&cell=c1-high&metric=total_tps"
shot "tokens per step by concurrency" 1200 720 1 "only=results&smoke=0&phase=decode&cell=c1-high&metric=tps"
shot "prefill by prompt size, 4 at once" 1200 720 1 "only=results&smoke=0&phase=prefill&cell=100K-c4&metric=prefill_tps"
shot "hermes throughput by concurrency" 1200 720 1 "only=results&smoke=0&phase=agent&cell=hermes-c4-high&metric=total_tps"
shot "openclaw time to first token by concurrency" 1200 720 1 "only=results&smoke=0&phase=agent&cell=openclaw-c1-high&metric=ttft"
shot "hermes server memory by concurrency" 1200 720 1 "only=results&smoke=0&phase=agent&cell=hermes-c4-high&metric=server_gb"
rm -rf "$profile"

when="$(date '+%Y-%m-%d %H:%M')"
{
  cat <<EOF
---
created: '$(date +%F)'
modified: '$(date +%F)'
post: "[[Qwen4 - Finding the Optimal Optimizer]]"
---
# Qwen benchmark v2 - Dashboard screenshots

Screenshots of the benchmark's status and results dashboard (\`qwen4/dashboard/\` in local-qwen-benchmark), captured automatically on $when, when the full run had finished $done of $total units. Results are from the full run only (repetition 1, and part of 2), so they're medians of one or two repetitions, not final numbers. For the post: [[Qwen4 - Finding the Optimal Optimizer]].

EOF
  for f in "$att"/"Qwen benchmark v2 - dashboard "*.png; do
    name="${f:t}"
    echo "## ${${name#Qwen benchmark v2 - dashboard }%.png}"
    echo
    echo "![[$name]]"
    echo
  done
} >"$note"
say "wrote $note"
