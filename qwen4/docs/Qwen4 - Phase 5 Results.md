---
created: '2026-12-05'
modified: '2026-12-05'
tags:
  - homelab
  - llm-serving
  - qwen4
  - hermes
  - openclaw
  - benchmarks
status: results-in
type: experiment
---

# Qwen4 — Phase 5 Results: Hermes vs OpenClaw on real tasks (2026-12-05)

Part of [[Qwen4 - Experiment Plan]]; the design is in [[Qwen4 - Phase 5 Plan]].

**Setup:** both agents ran against one oMLX 0.8.5 test server (Qwen4-35B-A3B oQ4e, MTP on, `:8003`), with no fallbacks and every helper model pointed at the same server. There were 8 tasks × 2 agents × 3 repetitions = 48 scored runs, one at a time, plus one warm-up per agent. OpenClaw ran at `medium` thinking (its production setting) and Hermes at `high`.

**Window:** 12:24–12:55, about 31 minutes, against the 1.5–2.5 hours planned. Restore was clean: prod oMLX was healthy and both gateways were back at 12:55:12, and neither production agent recorded a turn during the window. Every run stayed on the bench provider, and every request appears in the test server's log.

**Run:** `runs/phase5/p5-20261205/` (`results.jsonl`, transcripts and work dirs, never committed). Tables come from `phase5/summarize.py`.

## Accuracy: both are excellent

| Task | Hermes | OpenClaw |
|---|---|---|
| 1 Find a fact | 3/3 | 3/3 |
| 2 Trace across files | 3/3 | 3/3 |
| 3 Shell and counting | 3/3 | 3/3 |
| 4 Debug a log | 3/3 | 3/3 |
| 5 Fix a bug | 3/3 | 3/3 |
| 6 Add a feature (hidden tests) | 3/3 | 3/3 |
| 7 Data (percentiles to JSON) | 3/3 | **2/3** |
| 8 Multi-step write-up | 3/3 | 3/3 |
| **Total** | **24/24** | **23/24** |

The one miss: in repetition 2 of task 7, OpenClaw got every count and every p90 right but all three medians slightly off (865.7 vs 868.7). With an odd number of rows the median is the middle value, so it most likely used the wrong index. It got the task right in repetitions 1 and 3. Neither agent ever changed a file it was told not to change, edited the tests, or failed to finish.

## Speed: Hermes is about 3× faster per task

Medians over all 24 runs per agent:

| | Hermes | OpenClaw |
|---|---|---|
| **Wall time per task** | **17 s** | 47 s |
| Model time (sum of server request time) | **15 s** | 23 s |
| Agent overhead (wall − model) | **1.6 s** | 23.6 s |
| Model calls (main turns) | 5 | 6 |
| Helper requests | 0 | 3 (≈4 s) |
| Thinking tokens | 730 | 546 |
| Tool calls | 6 | 5 |
| Total wall time for all 24 runs | **7.3 min** | 20.9 min |

- **Most of OpenClaw's gap is its headless startup**, about 23 s on every run, which loads plugins in a temporary sandbox. The always-on production gateway doesn't pay this per message, so **this overstates OpenClaw's real-world gap.**
- **On model time alone, Hermes is still about 1.5× faster.** OpenClaw makes a small helper request after each tool step (1.4–3.3K prompt, ~90 tokens out), which in production goes to its decision model in the cloud. It also takes many more steps on the coding tasks: 15–17 model calls against 5–6 for Hermes on tasks 5 and 6, which is where it's slowest (task 6: 69 s of model time against 19 s).
- **Hermes thinks more per task** (`high` vs `medium`) but takes fewer steps, so its total generated tokens are lower (1,385 vs 1,517 median).
- **Prompts are similar in size.** Peak prompts were 16–17K for both, and about 40K for the log task. OpenClaw's headless prompt is leaner than its gateway's (~21K), because its plugin skills don't load in headless mode.

## Phase 5b: OpenClaw through its gateway (2026-12-05, after the cutover)

Headless `agent exec` pays about 23 s of startup on every run, which the always-on gateway doesn't. To measure OpenClaw as deployed, I ran an **isolated test gateway**:
- **Profile:** `openclaw --profile qwen4bench`, on loopback port 19123 with no channels or plugins. It used production's `agents.defaults`, `tools`, `session`, `messages` and `commands` settings, and its workspace was seeded with production's `AGENTS.md`, `IDENTITY.md` and `SOUL.md`.
- **Runs:** each run used a fresh session and a fixed working directory (`agents.defaults.cwd`) reset to the task's fixture. Hermes ran interleaved with it.
- **Server:** both agents used **production's new Qwen4 server** (`:8002`, oMLX 0.8.5, MTP on), so there was no downtime. Run: `runs/phase5/p5b-gw-20261205/`.

| 48 runs, prod Qwen4 | Hermes | OpenClaw (gateway) |
|---|---|---|
| Tasks passed | **24/24** | **24/24** |
| Median wall time per task | **18.6 s** | 24.9 s |
| Total wall time, 24 runs | **9.6 min** | 11.8 min |
| Median model calls / helper requests | 5 / 0 | 6 / 3 |
| Median thinking tokens | 683 | 629 |
| Median peak prompt | 17.0K | 25.1K |

| Task | Hermes median | OpenClaw median |
|---|---|---|
| 1 Find a fact | 16.8 s | 15.8 s |
| 2 Trace across files | 34.2 s | **24.4 s** |
| 3 Shell and counting | **6.5 s** | 20.8 s |
| 4 Debug a log | 36.1 s | **29.7 s** |
| 5 Fix a bug | **18.9 s** | 32.9 s |
| 6 Add a feature | **13.8 s** | 49.3 s |
| 7 Data | 26.0 s | 27.9 s |
| 8 Multi-step write-up | 18.2 s | 16.5 s |

- **Through the gateway, OpenClaw's agent overhead is about 1 s**, the same as Hermes's. The 23 s seen in Phase 5 was purely headless startup.
- **The remaining gap is about 1.3× at the median and 19% in total time,** and it comes almost entirely from the edit-and-test tasks (5 and 6). On those, OpenClaw takes 13–16 model calls against 5–6, plus a helper request per step. On the read-and-reason tasks (2, 4, 8) OpenClaw was actually a little faster, thinking less than Hermes (`medium` vs `high`).
- **The gateway prompt is bigger** (25K vs 17K peak), as expected with the bootstrap files and the full tool set.
- **Caveat:** these runs shared production's server with live traffic. The per-run split into model time and overhead is unreliable (live requests fall inside some runs' windows), but wall time and pass counts are not affected by that accounting.

## Verdict

- **Quality: a tie.** Across 96 scored runs on Qwen4, Hermes went 48/48 and OpenClaw 47/48. The single miss was a median-calculation slip in headless mode.
- **Efficiency: Hermes wins modestly as deployed.** It's about 1.3× faster at the median and spends 19% less time overall. The difference is concentrated in multi-step coding work, where OpenClaw takes about 2–3× as many steps. For reading, debugging and write-up tasks, they're even, or OpenClaw is slightly ahead.
- **MTP on is safe for agent work:** 96 runs had no malformed tool calls, stalls or fallbacks.

**Caveats:**
- 8 synthetic tasks don't cover chat, messaging or long multi-session work.
- The two agents ran at their production thinking levels, which differ.

## Follow-ups (status 2026-12-05)

- [x] **Cutover done (13:07).** Prod oMLX is now 0.8.5 + Qwen4-35B-A3B-oQ4e-mtp with MTP on (`omlx-085/prod`, same launchd job and port). Hermes (default and `reviewer` profiles) and OpenClaw point at it, and both were smoke-tested. `qwen4/cutover.sh rollback` restores 0.8.4 + Qwen3.8 from the backups in `~/.local/share/llm-serving-trial/cutover-backups/`.
- [x] **OpenClaw gateway measured** (Phase 5b above).
- [x] **Cleanup:** the Hermes `qwen4bench` profile and the OpenClaw `~/.openclaw-qwen4bench` profile were deleted, and the test gateway was stopped.
- [x] **ops.sh fixes:**
  - `down` now arms the watchdog itself (it was missed in the Phase 5 window).
  - The prod log path follows the plist.
  - The Hermes gateway is found in either launchd domain. The `hermes` CLI had re-registered it under `gui/` at 12:25, during the Phase 5 window. No Hermes messages were recorded then.
