---
created: '2026-12-04'
modified: '2026-12-04'
tags:
  - homelab
  - llm-serving
  - qwen4
  - benchmarks
status: results-in
type: experiment
---

# Qwen4 — Phase 1: OpenClaw traffic

What OpenClaw actually sends the local model. These numbers set the workload for the [[Qwen4 - Experiment Plan|experiment]].

## Source and method

- **Data:** assistant messages in each OpenClaw agent's `~/.openclaw/agents/<agent>/agent/openclaw-agent.sqlite` (`transcript_events`), read-only and metadata only. Each reply records provider, model, prompt tokens, cached tokens (`cacheRead`), output and reasoning tokens, stop reason, and start and end time.
- **Filter:** provider `omlx-macstudio` (Qwen3.8 on oMLX 0.8.4), 2026-11-27 to 2026-12-04. Requests that fell back to cloud models are excluded.
- **Cross-check:** the latest request matches the oMLX server log line for the same moment (1.06 s in OpenClaw vs 1.01 s server-side).
- **Why not the oMLX log alone:** it mixes OpenClaw, Hermes and benchmark traffic, and its IDs are per request, not per session, so it can't tell the clients apart.
- **Script:** `~/.local/share/llm-serving-trial/qwen4-exp/phase1_traffic.py`. Per-request rows: `phase1_requests.csv`.

## Results (n = 1,302 requests)

| Agent | Requests |
|---|---:|
| `main` (HomeLab) | 1,088 |
| MozzyBot | 120 |
| `general` | 94 |

| Metric | p10 | p50 | p90 | max |
|---|---:|---:|---:|---:|
| Prompt tokens | 8,640 | 11,977 | 42,997 | 51,573 |
| Cached tokens | 7,894 | 11,625 | 41,720 | 48,618 |
| Cache hit fraction | 0.8 | 1.0 | 1.0 | 1.0 |
| Output tokens | 19 | 91 | 415 | 3,558 |
| Reasoning tokens | 6 | 22 | 229 | 3,477 |
| Latency, seconds | 1.0 | 3.5 | 29.1 | 221.5 |

- **Cold requests:** 2% of requests had less than 10% of the prompt cached.
- **Thinking:** 100% of requests had reasoning tokens. Thinking is always on, but usually short.
- **Stop reason:** 70% `toolUse` (913), 30% `stop` (389). Most turns end in a tool call.

**Concurrency** (share of busy time at each number of in-flight requests, measured client-side so queueing is included):

| In flight | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Share of busy time | 86.2% | 7.7% | 1.6% | 2.5% | 1.9% |

Hermes traffic on the same server isn't counted here, so the server's real concurrency was somewhat higher.

## Split: interactive vs cron (added 2026-12-04)

The headline numbers above blend two kinds of traffic. **780 of the 1,302 requests (60%) come from two hourly cron jobs on `main`:** "Proxmox LXC community-scripts version watch" at :00 and "Unraid app-center version watch" at :30. Nobody waits on those. Interactive traffic (Discord, WhatsApp, dashboard, subagents, MozzyBot, `general`) looks very different. Sessions are classified by `session_key` in each agent's `session_windows` (`cron:` vs everything else). Rerun with `phase1_traffic.py --class interactive|cron`.

| Metric (p10 / p50 / p90) | Interactive (n = 522) | Cron (n = 780) |
|---|---|---|
| Prompt tokens | 25.4K / **38.5K** / 45.9K | 8.6K / 11.5K / 14.1K |
| Cold requests (<10% cached) | 4% | 1% |
| Output tokens | 105 / **228** / 560 | 17 / 84 / 130 |
| Reasoning tokens | 22 / 91 / 410 | 5 / 13 / 56 |
| Latency, seconds | 2.8 / **8.5** / 50.9 | 0.9 / 3.2 / 4.7 |
| Ends in a tool call | 91% | 56% |
| Single request in flight (share of busy time) | 84% (peak 5) | 97% (peak 2) |

**OpenClaw's request envelope.** Captured with `capture_openclaw.py`, which runs a fake server and changes no config. It's **21.3K Qwen4 tokens**: a 17.5K-token system prompt plus 12 tools (about 3.3K). It's sent with `reasoning_effort: "medium"` and `x-session-affinity` and `session_id` headers. This matches `general`'s first turns (20.9–21.0K) and sits just below the interactive p10. Interactive prompts are this envelope plus conversation history. Cron sessions start smaller (8.5–11.5K).

## What this means for the experiment

1. **Rank on interactive traffic.** That's where someone waits. Cron latency is already about 3 s, and nobody reads it live.
2. **Single-stream speed matters most.** Interactive traffic has one request in flight 84% of the time, which favors MTP. The 16% overlap (peak 5) is where batching pays off, mostly subagents and agents colliding with a cron run. C1/C2/C4 covers it.
3. **Warm is the normal case** (96% of interactive requests). Cold cells describe new sessions and post-compaction turns.
4. **Thinking is always on** at `reasoning_effort: "medium"`, so "thinking on" in the harness should send exactly that.
5. **Prompts are long.** Interactive median is 38.5K and p90 is 45.9K, so jobs should be the 21.3K envelope plus conversation history up to about 25K and 40K. The 12K size only fits cron.
6. **Replies:** interactive median is 228 tokens and p90 560. A 512-token cap sits around p85.
