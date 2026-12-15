#!/bin/bash
# Overnight check of the 2026-12-06 batching change on the PROD oMLX server (:8002):
# max_concurrent_requests 4 -> 8 and chunked_prefill false -> true.
#
#   windows/batching_bench.sh            (about 25 min; gateways are paused for the whole window)
#   windows/batching_bench.sh off-only   (about 10 min: only the chunked-prefill-OFF half)
#
# 1. ops.sh down: pause OpenClaw (drains active work), stop Hermes, wait for oMLX to go idle; then
#    restart prod oMLX on its own so only this script talks to it.
# 2. Chunked prefill ON (the new prod config): warm thinking-on cells at C1/C2/C4/C6/C8 with the
#    OpenClaw jobs, then prefill_interference.py x3.
# 3. Chunked prefill OFF (temporarily): prefill_interference.py x3, then C4 and C8 for comparison.
# 4. Always (EXIT trap): set chunked_prefill back to true, ops.sh up, verify. ops.sh's watchdog
#    restores prod after 1 h if this script dies without running its trap (kill -9, reboot); in that
#    case check scheduler.chunked_prefill in settings.json by hand.
# Results: runs/batching-<date>/ (gitignored), summary in runs/batching-<date>/summary.md.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"  # the qwen4/ folder; cd "$HERE"
export TMPDIR="$(getconf DARWIN_USER_TEMP_DIR)"   # never a scratchpad TMPDIR near ~/.openclaw state
export PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
U="gui/$(id -u)"; LABEL=com.homelab.omlx; PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
SETTINGS="$HOME/.local/share/llm-serving-trial/omlx-085/prod/state/settings.json"
SERVER_LOG="$(plutil -extract StandardErrorPath raw "$PLIST")"
BASE=http://127.0.0.1:8002/v1; MODEL=Qwen4-35B-A3B-oQ4e-mtp
RUN="runs/batching-$(date +%Y%m%d-%H%M)"; mkdir -p "$RUN"
say() { echo "$(date '+%F %T') $*" | tee -a "$RUN/window.log"; }
healthy() { curl -s -m 5 "$BASE/models" | grep -q '"id"'; }
chunked() { python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["scheduler"]["chunked_prefill"])' "$SETTINGS"; }

prod_start() {
  launchctl print "$U/$LABEL" >/dev/null 2>&1 || launchctl bootstrap "$U" "$PLIST"
  for _ in $(seq 1 60); do healthy && return 0; sleep 5; done
  say "ERROR: prod oMLX not healthy after 5 min"; return 1
}
set_chunked() {  # true|false: edit settings.json only while prod is stopped (oMLX rewrites it on start)
  launchctl bootout "$U/$LABEL" 2>/dev/null
  # bootout can return while launchd still lists the job; prod_start would then skip the bootstrap
  # (this happened on 2026-12-06 03:15), so wait until the job is really gone and the port is free
  for _ in $(seq 1 60); do launchctl print "$U/$LABEL" >/dev/null 2>&1 || lsof -tiTCP:8002 -sTCP:LISTEN >/dev/null 2>&1 || break; sleep 1; done
  launchctl print "$U/$LABEL" >/dev/null 2>&1 && { say "ERROR: $LABEL still loaded 60 s after bootout"; return 1; }
  python3 -I - "$SETTINGS" "$1" <<'EOF'
import json, os, sys
p, v = sys.argv[1], sys.argv[2] == "true"
d = json.load(open(p)); d["scheduler"]["chunked_prefill"] = v
t = p + ".tmp"; json.dump(d, open(t, "w"), indent=2); os.chmod(t, 0o600); os.replace(t, p)
EOF
  prod_start && say "prod oMLX restarted with chunked_prefill=$(chunked), max_concurrent_requests=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["scheduler"]["max_concurrent_requests"])' "$SETTINGS")"
}
restore() {
  trap - EXIT INT TERM
  say "== restore"
  [ "$(chunked)" = "True" ] || set_chunked true
  ops/ops.sh up >>"$RUN/window.log" 2>&1
  say "restored: chunked_prefill=$(chunked); $(ops/ops.sh status | tr '\n' ';')"
}
bench() {  # label concurrency [extra args]
  local label=$1 c=$2; shift 2
  say "bench $label C$c"
  python3 -I harness/bench.py --base-url "$BASE" --model "$MODEL" --label "$label" --concurrency "$c" --cache warm \
    --thinking on --out "$RUN" --server-log "$SERVER_LOG" --turn-salt "night-c$c" "$@" >"$RUN/$label-c$c.stdout" 2>&1
  python3 -I - "$RUN/${label}__c$c-warm-thinkon/summary.json" <<'EOF' 2>&1 | tee -a "$RUN/window.log"
import json, sys
s = json.load(open(sys.argv[1]))
print(f"    errors {s['errors']}, agg {s['aggregate_tps']:.1f} tok/s, ttft p50 {s['ttft_p50_s'] or 0:.2f}s, "
      f"decode p50 {s['decode_tps_p50'] or 0:.1f}, cached {s['cached_fraction_mean'] or 0:.2f}, wired {s['peak_wired_gib']:.1f} GiB")
EOF
}
interference() {  # label
  say "interference $1"
  python3 -I harness/prefill_interference.py --base-url "$BASE" --model "$MODEL" --label "$1" --reps 3 --out "$RUN" \
    >"$RUN/interference-$1.stdout" 2>&1
  tail -14 "$RUN/interference-$1.stdout" >>"$RUN/window.log"
}

trap restore EXIT INT TERM
say "== batching bench start ($RUN)"
ops/ops.sh down 1 >>"$RUN/window.log" 2>&1
prod_start || exit 1
say "prod oMLX up alone: chunked_prefill=$(chunked)"

# --- chunked prefill ON (prod config); `./batching_bench.sh off-only` skips this half
if [ "${1:-}" != off-only ]; then
  bench warmup-chunked-on 1 --warmup --limit 4   # throwaway: absorbs the first-cell-after-start slowdown
  for c in 1 2 4 6 8; do bench chunked-on "$c"; done
  interference chunked-on
fi

# --- chunked prefill OFF (comparison only)
set_chunked false || exit 1
bench warmup-chunked-off 1 --warmup --limit 4
interference chunked-off
for c in 4 8; do bench chunked-off "$c"; done

restore
python3 -I - "$RUN" <<'EOF' >"$RUN/summary.md"
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
print(f"# Batching bench {run.name}\n")
print("Prod oMLX :8002, Qwen4 MTP on, max_concurrent_requests 8. Warm thinking-on cells, OpenClaw jobs (12 per cell, 512-token cap).\n")
print("| Cell | Agg tok/s | TTFT p50 s | Decode p50 tok/s | Cached | MTP accept | Errors |\n|---|---:|---:|---:|---:|---:|---:|")
for d in sorted(run.glob("chunked-*__c*-warm-thinkon")):
    s = json.loads((d / "summary.json").read_text())
    acc = (s.get("server") or {}).get("accept_rate")
    print(f"| {d.name.split('__')[0]} C{s['concurrency']} | {s['aggregate_tps']:.0f} | {s['ttft_p50_s'] or 0:.2f} | "
          f"{s['decode_tps_p50'] or 0:.0f} | {s['cached_fraction_mean'] or 0:.2f} | {acc if acc is None else f'{acc:.0%}'} | {s['errors']} |")
print("\nPhase 4 reference (test server :8003, max 4, chunked off, MTP on): agg 111 / 125 / 161 tok/s at C1 / C2 / C4; TTFT 0.46 / 0.95 / 1.01 s.\n")
print("## Cold 40K prompt arriving while a reply streams\n")
print("| Config | Cold TTFT s | Warm gap before s | Warm gap during (median / max) s | Warm chunks/s before → during |\n|---|---:|---:|---:|---:|")
for d in sorted(run.glob("interference__*")):
    s = json.loads((d / "summary.json").read_text())
    f = lambda k, n=2: "—" if s.get(k) is None else f"{s[k]:.{n}f}"
    print(f"| {s['label']} ({s['ok']}/{s['reps']} ok{'' if s['all_warm_outlasted'] else ', warm ended early'}) | {f('median_cold_ttft_s',1)} | "
          f"{f('median_warm_gap_median_before_s',3)} | {f('median_warm_gap_median_during_s')} / {f('median_warm_gap_max_during_s')} | "
          f"{f('median_warm_chunks_per_s_before',1)} → {f('median_warm_chunks_per_s_during',1)} |")
EOF
say "== done: $RUN/summary.md"
