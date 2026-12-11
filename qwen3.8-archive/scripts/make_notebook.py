"""Generate the checked-in, independently rerunnable experiment notebook."""
import json
from pathlib import Path

cells=[]
def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s): cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]})

md('''# Two agents, one Qwen: serial MTP versus continuous batching

This notebook controls the Mac Studio experiment over loopback. It freezes Hermes/OpenClaw envelopes, separates timing from Claude judging, and retains raw streamed events. Private prompt payloads live under `private/` and `runs/`, both ignored by git. Review before publishing.

**Comparison boundary:** oMLX and MTPLX share the optimized checkpoint's tensor payloads, with a verified layout adapter for oMLX. Ollama uses the installed NVFP4/MXFP8 package; its results compare practical configurations, not identical weights. Engines and MLX versions differ and are recorded.

**Ollama decoding:** calibration logs confirm default speculative decoding is active. The legacy internal ID `ollama-ar` is a configuration identifier, not a claim that speculation is disabled. Human-facing plots use the corrected label. MTPLX AR versus MTP supplies the controlled on/off comparison.

**Native-kernel extension:** `BENCH_ENGINES=omlx-ar,omlx-ar-native` selects the paired kernels-off/kernels-built pilot and full comparison; the baseline is repeated under current machine conditions. `BENCH_ENGINES=omlx-ar-native` also supports a native-only rerun. The cloned native environment preserves the pinned source and existing dependencies. Runtime paths, kernel availability and compiled-library hashes are frozen in each new manifest. Availability does not establish which kernels the model uses or a performance benefit.

**Primary condition:** loaded model, cold long prefix. The shared HF template renders the entire messages/tools envelope once; oMLX/MTPLX receive raw `/v1/completions`, Ollama receives `/api/generate` with `raw=true`, thinking off and context 65536. Reported token counts must match the frozen expected counts. Cache controls plus early identifiers prevent long-prefix reuse. MLX trials require zero reported reuse; Ollama's separate practical comparison permits at most four shared header tokens and retains their count. Startup and unmeasured warmup are separate. Fixed backlog: 16 jobs, client concurrency 1/2/4, 3 repeats. Decode rate from streamed chunk timestamps is approximate. Queued waiting counts toward user-visible latency. No p95 inference from three trial repeats.
''')
code('''import os, json, socket
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
PROJECT = Path.cwd()
STAGE = os.environ.get("BENCH_STAGE", "analysis")  # analysis, calibrate, pilot, cache-pilot, mtp-norm-diagnostic, main, warm, judge
RUN_ID = os.environ.get("BENCH_RUN_ID")
print({"host": socket.gethostname(), "stage": STAGE, "project": str(PROJECT)})
''')
md('''## Frozen prompts and synthetic workloads
Prompt capture uses Hermes's offline builder and an isolated OpenClaw fake-completion endpoint. Capture does not call an inference engine. Dynamic content is frozen once. Full private captures are never included in Claude judge payloads.
''')
code('''from qwen_bench.workloads import performance_tasks, quality_tasks
manifest_path = PROJECT / "prompt-manifest.json"
if manifest_path.exists():
    display(pd.DataFrame(json.loads(manifest_path.read_text())).T)
print({"performance_tasks": len(performance_tasks()), "quality_tasks": len(quality_tasks())})
''')
md('''## Timing and service isolation
The runner saves the loaded launchd services, freezes agent GUI/gateway processes, and stops managed inference services. `finally` restores the original state. Each run also retains a recovery receipt: `python -m qwen_bench.host restore <receipt.json>`.

Raw request/response files may contain private context. Keep the run directory local. A per-trial condition checkpoint supports resumption without overwriting incomplete evidence.
''')
code('''from qwen_bench.experiment import run_experiment
if STAGE == "mtp-norm-diagnostic":
    assert socket.gethostname().startswith("macstudio"), "Timing must run on the Mac Studio"
    from qwen_bench.mtp_validation import run_norm_diagnostic
    RUN_PATH = Path(await run_norm_diagnostic(PROJECT, Path(os.environ["BENCH_MTP_NORM_OVERLAY_MANIFEST"]), RUN_ID))
    (PROJECT / "last-run.txt").write_text(str(RUN_PATH))
elif STAGE in ("calibrate", "pilot", "cache-pilot", "main", "warm"):
    assert socket.gethostname().startswith("macstudio"), "Timing must run on the Mac Studio"
    RUN_PATH = Path(await run_experiment(PROJECT, STAGE, RUN_ID))
    (PROJECT / "last-run.txt").write_text(str(RUN_PATH))
else:
    RUN_PATH = PROJECT / "runs" / (RUN_ID if RUN_ID else Path((PROJECT / "last-run.txt").read_text().strip()).name)
print("Run:", RUN_PATH)
''')
md('''## Throughput and latency
Makespan ends when all requests reach the terminal stream event. Content makespan ends at the last generated content. Both are retained because stream closure can be delayed. Successful request throughput includes early EOS; output length and truncation are shown separately. Missing token counts yield missing rates rather than estimated counts.
''')
code('''from qwen_bench.report import load_trials, primary_trials, engine_label, timing_complete
if not timing_complete(RUN_PATH):
    print("PARTIAL RESULTS: timing is still running or stopped early; only validated conditions count toward comparisons.")
trials = load_trials(RUN_PATH)
rows = [{k:v for k,v in t.items() if k != "requests"} for t in trials]
summary = pd.json_normalize(rows)
display(summary[[c for c in ["condition","endpoint.label","concurrency","successful_requests","completed_answers","makespan_s","aggregate_tok_s","successful_generations_per_min","completed_answers_per_min","cache_evidence.observed","validated","pairwise_generated_window_overlap_s"] if c in summary]])
requests = pd.DataFrame([{ "engine": t["endpoint"]["label"], "concurrency":t["concurrency"], "condition":t["condition"], "validated":t["validated"], "profile":r.get("profile"), "task_id":r.get("task_id"), "truncated":r["truncated"], "workload":t["condition"].split("-")[0], **r["metrics"]} for t in trials for r in t["requests"]])
valid_requests = requests[requests.success & requests.validated & requests.workload.isin(["throughput","single","pair","pilot","warm"])]
display(valid_requests.groupby(["workload","engine","concurrency","profile"])[["ttft_visible_s","ready_to_first_visible_s","decode_tok_s"]].median())
''')
code('''throughput = pd.json_normalize([{k:v for k,v in t.items() if k != "requests"} for t in primary_trials(trials)])
if not throughput.empty:
    fig, ax = plt.subplots(1, 2, figsize=(12,4))
    for label, group in throughput.groupby("endpoint.label"):
        med = group.groupby("concurrency")[["makespan_s","aggregate_tok_s"]].median()
        ax[0].plot(med.index, med.makespan_s, "o-", label=engine_label(label))
        ax[1].plot(med.index, med.aggregate_tok_s, "o-", label=engine_label(label))
    ax[0].set(ylabel="16-job makespan (seconds)", xlabel="Client concurrency")
    ax[1].set(ylabel="Aggregate output tokens/second", xlabel="Client concurrency")
    ax[1].legend(); fig.tight_layout()
    fig.savefig(RUN_PATH / "throughput.png", dpi=180)
summary.drop(columns=["requests"],errors="ignore").to_json(RUN_PATH / "trial-summary.json", orient="records", indent=2)
''')
code('''# Practical comparison includes explicitly labelled Ollama weights/header reuse.
practical = pd.json_normalize([{k:v for k,v in t.items() if k != "requests"} for t in trials if t["validated"] and t["condition"].startswith(("throughput-", "warm-throughput-"))])
if not practical.empty:
    fig, ax = plt.subplots(1, 2, figsize=(12,4))
    for label, group in practical.groupby("endpoint.label"):
        med = group.groupby("concurrency")[["makespan_s","aggregate_tok_s"]].median()
        ax[0].plot(med.index, med.makespan_s, "o-", label=engine_label(label))
        ax[1].plot(med.index, med.aggregate_tok_s, "o-", label=engine_label(label))
    ax[0].set(xlabel="Client concurrency",ylabel="16-job makespan (seconds)")
    ax[1].set(xlabel="Client concurrency",ylabel="Aggregate output tokens/second")
    ax[1].legend(fontsize=8)
    fig.suptitle("Practical configurations; inspect weight and cache qualifiers")
    fig.tight_layout(); fig.savefig(RUN_PATH / "throughput-practical.png", dpi=180)
''')
md('''## Answer evaluation: local checks, then Claude
Quality tasks have references. Exact integers and JSON objects are checked locally. Open-ended answers are judged using synthetic task text, reference, and answer only, with engine identity hidden. The rubric scores correctness independently of style. Claude calls run after timing and service restoration. The key is read only from the Mac Studio's `~/.env`.
''')
code('''from qwen_bench.workloads import objective_score
task_data = json.loads((RUN_PATH / "tasks.json").read_text())
task_map = {t["id"]:t for t in (task_data["quality"] if isinstance(task_data, dict) else task_data)}
quality_rows = []
for t in trials:
    if t["condition"].startswith("quality-") and t["validated"]:
        for r in t["requests"]:
            quality_rows.append({"engine":t["endpoint"]["label"],"concurrency":t["concurrency"],"profile":r["profile"],"task_id":r["task_id"],"truncated":r["truncated"], **objective_score(task_map[r["task_id"]], r["text"])})
if quality_rows:
    quality_df = pd.DataFrame(quality_rows)
    display(quality_df[quality_df.applicable].groupby(["engine","concurrency","profile"]).passed.agg(["sum","count","mean"]))
    quality_df.to_json(RUN_PATH / "objective-scores.json", orient="records", indent=2)
if STAGE == "judge":
    from qwen_bench.judge import grade_run
    judge_summary = grade_run(RUN_PATH, budget_usd=4.0)
    print(judge_summary)
    assert not judge_summary["errors"] and judge_summary["complete"]==judge_summary["unique_answers"], "Grading incomplete; inspect saved ledger before resuming"
''')
code('''grade_dir = RUN_PATH / "claude-grades"
if (grade_dir / "mapping.json").exists():
    graded=[]
    for item in json.loads((grade_dir / "mapping.json").read_text()):
        path=grade_dir / ("grade-"+item["grade_id"]+".json")
        if path.exists():
            value=json.loads(path.read_text())
            if value.get("status")=="complete": graded.append({**item, **value["grade"]})
    if graded:
        grades=pd.DataFrame(graded)
        display(grades.groupby(["engine","concurrency","profile"])[["correctness","instruction_following"]].agg(["mean","count"]))
        grades.drop(columns=["reason"],errors="ignore").to_json(RUN_PATH / "judge-scores.json",orient="records",indent=2)
''')
md('''## Interpretation and reproducibility
Inspect `manifest.json`, per-engine launch/startup receipts, host telemetry, cache counters, token lengths and raw stream events before interpreting charts. Different-weight Ollama results are labelled separately. The three repeats support medians and observed spread, not strong tail-latency or universal accuracy claims. Warm-prefix findings require their own labelled experiment; cold-prefix results do not establish warm-cache behavior.
''')
root=Path(__file__).resolve().parents[1]
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Qwen benchmark (Mac Studio)','language':'python','name':'qwen-benchmark'},'language_info':{'name':'python','version':'3.13'}},'nbformat':4,'nbformat_minor':5}
for i,c in enumerate(cells): c['id']=f'benchmark-{i:02d}'
(root/'Benchmark.ipynb').write_text(json.dumps(nb,indent=1)+'\n')
