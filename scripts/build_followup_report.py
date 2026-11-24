"""Build the final report and figures using only sanitized numeric snapshots."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from statistics import median

LABELS={'omlx-ar-native':'oMLX AR, native + norm overlay',
        'omlx-mtp-native':'oMLX MTP, native + norm overlay',
        'mtplx-ar':'MTPLX AR (serial)', 'mtplx-mtp':'MTPLX MTP depth 3 (serial)',
        'ollama-ar':'Ollama default speculation (different weights)'}


def read(path):return json.loads(path.read_text())
def med(values):
    values=[v for v in values if v is not None]
    return median(values) if values else None
def fmt(value,digits=2):return '—' if value is None else f'{value:.{digits}f}'


def summarize(rows):
    times=[r['makespan_s'] for r in rows]
    return {'trials':len(rows),'makespan':med(times),'range':(min(times),max(times)),
            'tok_s':med([r['aggregate_tok_s'] for r in rows]),
            'req_s':med([r['successful_requests']/r['makespan_s'] for r in rows])}


def write_once(path,data):
    data=data.encode() if isinstance(data,str) else data
    if path.exists():
        if path.read_bytes()!=data:raise FileExistsError('Refusing to replace a different generated artifact: '+path.name)
    else:path.write_bytes(data)


def figures(output,cold,warm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name,rows,title in [('throughput.png',cold,'Cold long prefixes · three repetitions'),
                            ('warm-throughput.png',warm,'Cache-enabled chat replay · one repetition')]:
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for label in LABELS:
            groups={c:[t for t in rows if t['configuration']==label and t['concurrency']==c] for c in [1,2,4]}
            for axis,key,ylabel in [(axes[0],'makespan_s','16-request makespan (seconds)'),
                                    (axes[1],'aggregate_tok_s','Aggregate output tokens/second')]:
                values=[[t[key] for t in groups[c] if t[key] is not None] for c in [1,2,4]]
                if any(not v for v in values):continue
                y=[median(v) for v in values]
                err=[[m-min(v) for v,m in zip(values,y)],[max(v)-m for v,m in zip(values,y)]] if len(values[0])>1 else None
                axis.errorbar([1,2,4],y,yerr=err,marker='o',capsize=3,label=LABELS[label])
                axis.set(xlabel='Client concurrency',ylabel=ylabel,xticks=[1,2,4]);axis.grid(alpha=.2)
        handles,labels=axes[1].get_legend_handles_labels()
        fig.suptitle(title);fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=8)
        fig.tight_layout(rect=[0,.19,1,.94])
        buffer=BytesIO();fig.savefig(buffer,format='png',dpi=180,metadata={'Software':'local-qwen-benchmark'});plt.close(fig)
        write_once(output/name,buffer.getvalue())


def speculation_section(cold, warm):
    groups = defaultdict(list)
    for phase, source in (("Cold", cold), ("Warm chat", warm)):
        for trial in source:
            groups[(phase, trial["configuration"], trial["concurrency"])].append(trial)

    def total(records, field):
        values = [r[field] for r in records if r.get(field) is not None]
        return sum(values) if values else None

    def pair(left, right):
        return f"{left}/{right}" if left is not None and right is not None else "—"

    def row(*cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    lines = [
        "## Speculative decoding during measured workloads", "",
        "These tables cover the fixed 16-request cold and warm workloads. The snapshot retains each trial’s counters, availability and collection scope for the other measured workloads. A dash marks an unavailable count.", "",
        "### oMLX INFO log excerpts", "",
        "| Phase | Configuration | Clients | Excerpts/trials | Segments | Server IDs observed/requests | Head accepted/examined | Draft emits | Copy accepted/drafted | Batch activated/parked | Multirow verify traces |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (phase, configuration, c), trials in groups.items():
        if not configuration.startswith("omlx"):
            continue
        records = [t["speculation"] for t in trials]
        observed = sum(r.get("observed_segments") is not None for r in records)
        requested = sum(t["requested_requests"] for t in trials)
        lines.append(row(
            phase, LABELS[configuration], c, pair(observed, len(trials)),
            fmt(total(records, "observed_segments"), 0), pair(total(records, "observed_request_uids"), requested),
            pair(total(records, "head_accepted"), total(records, "head_examined_positions")),
            fmt(total(records, "draft_emits"), 0),
            pair(total(records, "context_copy_accepted"), total(records, "context_copy_drafted")),
            pair(total(records, "batch_activation_messages"), total(records, "batch_parking_messages")),
            fmt(total(records, "observed_multirow_verify_cycles"), 0),
        ))
    lines += [
        "",
        "Logger timing can leave gaps at trial boundaries. An excerpt can contain several segments for one server request ID. The table counts IDs within each excerpt without linking them to individual client requests. Learned-head acceptance uses examined positions as its denominator. Draft emits can include context copy, whose counters appear separately when logged. oMLX AR has MTP disabled. Activation and parking count log messages. The separate DEBUG diagnostic provides per-cycle evidence of multirow head acceptance. INFO can omit these traces, so their absence leaves batch execution unresolved.", "",
        "### MTPLX latest metrics at trial end", "",
        "| Phase | Configuration | Clients | Latest counters available/trials | Median head accepted | Median head drafted | Median rejections | Median verify calls | Observed depths |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (phase, configuration, c), trials in groups.items():
        if not configuration.startswith("mtplx"):
            continue
        records = [t["speculation"] for t in trials if t["speculation"]["available"]]
        fields = ("accepted_drafts", "drafted_tokens", "rejected_drafts", "verify_calls")
        depths = ", ".join(str(n) for n in sorted({r["mtp_depth"] for r in records})) or "—"
        lines.append(row(phase, LABELS[configuration], c, pair(len(records), len(trials)),
                         *(fmt(med([r[field] for r in records]), 1) for field in fields), depths))
    lines += [
        "",
        "Each metrics snapshot describes the last completed request visible at trial end. Medians summarize those per-trial samples. Requests outside the latest snapshot are outside this sample. Per-depth and context-copy counters are available in the snapshot when the server reported them.", "",
        "### Ollama default speculative decoder", "",
        "| Phase | Clients | Excerpts with summaries/trials | Logged summaries/requests | Native accepted/drafted |",
        "|---|---:|---:|---:|---:|",
    ]
    for (phase, configuration, c), trials in groups.items():
        if configuration != "ollama-ar":
            continue
        records = [t["speculation"] for t in trials]
        observed = sum(r["available"] for r in records)
        requested = sum(t["requested_requests"] for t in trials)
        lines.append(row(phase, c, pair(observed, len(trials)),
                         pair(total(records, "observed_request_summaries"), requested),
                         pair(total(records, "accepted_tokens"), total(records, "drafted_tokens"))))
    lines += [
        "",
        "Counts use Ollama’s native request-summary definitions and installed NVFP4/MXFP8 weights. The other engines use separate counters and denominators.", "",
    ]
    return lines


def build(output):
    data=read(output/'measurements.json');trials=data['trials']
    provenance=read(output/'provenance.json');quality=read(output/'quality.json');judge=read(output/'judge-summary.json')
    cold=[t for t in trials if t['condition'].startswith('throughput-')]
    warm=[t for t in trials if t['condition'].startswith('warm-throughput-')]
    groups=defaultdict(list)
    for t in cold:groups[(t['configuration'],t['concurrency'])].append(t)
    if len(groups)!=15 or any(len(v)!=3 for v in groups.values()):raise ValueError('Repeated cold matrix incomplete')
    figures(output,cold,warm)
    lines=['# Local Qwen: final serving comparison','',
           'Completed November 24 study on the 128 GiB M4 Max Mac Studio. The fixed backlog contains eight Hermes and eight OpenClaw prompt envelopes. Cold-prefix requests use identical rendered bytes across configurations, including tool schemas, with post-template cache isolation. Warm replay is a separate cache-enabled native-chat deployment comparison.','',
           'oMLX and MTPLX share checkpoint tensor payloads. Both native oMLX modes use the same explicit norm-convention overlay and existing native kernels. MTPLX uses serial scheduling in both AR and depth-3 MTP modes. Ollama uses its installed default speculative decoder and a different NVFP4/MXFP8 package. Its legacy ID `ollama-ar` does not mean speculation is off. Runtime dependency versions differ and are pinned in provenance.','',
           '## Cold fixed 16-request backlog','',
           '| Configuration | Clients | Trials | Median makespan (s) | Observed range (s) | Output tok/s | Generation req/s |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for (label,c),rows in sorted(groups.items()):
        s=summarize(rows);lo,hi=s['range']
        lines.append(f'| {LABELS[label]} | {c} | {s["trials"]} | {fmt(s["makespan"])} | {fmt(lo)}–{fmt(hi)} | {fmt(s["tok_s"])} | {fmt(s["req_s"],4)} |')
    lines+=['','![Cold backlog comparison](throughput.png)','',
            'Makespan includes queueing, prefill, generation and the terminal stream event. Output tok/s counts actual generated tokens. Generation requests include capped replies; they are not all complete answers. The performance budget is 512 output tokens, and truncation is retained. Ranges are observed extrema from three trials, not confidence intervals or p95 estimates.','',
            '## Queue-inclusive time to first visible token','',
            '| Configuration | Clients | Median of trial medians (s) | Observed trial-median range (s) |',
            '|---|---:|---:|---:|']
    for (label,c),rows in sorted(groups.items()):
        values=[med([r['metrics']['ready_to_first_visible_s'] for r in t['requests']]) for t in rows]
        values=[v for v in values if v is not None]
        lines.append(f'| {LABELS[label]} | {c} | {fmt(med(values))} | {fmt(min(values))}–{fmt(max(values))} |')
    lines+=['','## Matched single requests','',
            '| Configuration | Profile | Requests | Median input tokens | TTFT (s) | Stream decode tok/s, approximate |',
            '|---|---|---:|---:|---:|---:|']
    singles=defaultdict(list)
    for t in trials:
        if t['condition'].startswith('single-'):
            for r in t['requests']:singles[(t['configuration'],r['profile'])].append(r)
    for (label,profile),rows in sorted(singles.items()):
        lines.append(f'| {LABELS[label]} | {profile} | {len(rows)} | {fmt(med([r["metrics"]["input_tokens"] for r in rows]),0)} | {fmt(med([r["metrics"]["ttft_visible_s"] for r in rows]))} | {fmt(med([r["metrics"]["decode_tok_s"] for r in rows]))} |')
    lines+=['','Decode rates use usage counts and first/last streamed content chunks. Chunks can contain multiple tokens; these are not exact token-level interarrival rates.','',
            '## Simultaneous Hermes + OpenClaw pairs','',
            '| Configuration | Pairs | Median makespan (s) | Hermes queued TTFT (s) | OpenClaw queued TTFT (s) | Median generated-window overlap (s) |',
            '|---|---:|---:|---:|---:|---:|']
    for label in LABELS:
        rows=[t for t in trials if t['configuration']==label and t['condition'].startswith('pair-hermes-openclaw-')]
        h=[r['metrics']['ready_to_first_visible_s'] for t in rows for r in t['requests'] if r['profile']=='hermes']
        o=[r['metrics']['ready_to_first_visible_s'] for t in rows for r in t['requests'] if r['profile']=='openclaw']
        lines.append(f'| {LABELS[label]} | {len(rows)} | {fmt(med([t["makespan_s"] for t in rows]))} | {fmt(med(h))} | {fmt(med(o))} | {fmt(med([t["pairwise_generated_window_overlap_s"] for t in rows]))} |')
    lines+=['','The pair requests start together under different agent envelopes. Window overlap describes streamed response windows, not continuous simultaneous GPU execution. Plain/plain and homogeneous Hermes/Hermes and OpenClaw/OpenClaw controls are retained in the snapshot and notebook.','',
            '## Cache-enabled chat replay','',
            '| Configuration | Clients | Makespan (s) | Output tok/s | Observed cache state |',
            '|---|---:|---:|---:|---|']
    for t in sorted(warm,key=lambda t:(t['configuration'],t['concurrency'])):
        lines.append(f'| {LABELS[t["configuration"]]} | {t["concurrency"]} | {fmt(t["makespan_s"])} | {fmt(t["aggregate_tok_s"])} | {t["cache_state"]} |')
    lines+=['','![Cache-enabled comparison](warm-throughput.png)','',
            'One repetition per condition. Caches are enabled and prefixes primed; the observed counter state determines whether reuse occurred. Native chat rendering and retained cache policies can differ across servers. These rows are not pooled with the cold raw-prompt study.','',
            '## Serial MTPLX versus batched oMLX','',
            '| Workload | Configuration | Clients | Trials | Median makespan (s) | Output tok/s |',
            '|---|---|---:|---:|---:|---:|']
    for scope,source in [('Cold raw prompts',cold),('Cache-enabled chat',warm)]:
        for label,c in [('mtplx-mtp',1),('omlx-ar-native',4),('omlx-mtp-native',4)]:
            rows=[t for t in source if t['configuration']==label and t['concurrency']==c]
            s=summarize(rows)
            lines.append(f'| {scope} | {LABELS[label]} | {c} | {s["trials"]} | {fmt(s["makespan"])} | {fmt(s["tok_s"])} |')
    lines+=['','Each strategy processes the same fixed 16-job backlog. The table selects the serial single-client operating point and four-client batching; the full matrix above also includes two clients and single-client oMLX. Cold and cache-enabled rows answer different deployment questions.','',
            '## Reference checks and blinded Claude grading','',
            '| Configuration | Clients | Profile | Objective passed/checked | Judge scored/eligible | Mean correctness /4 |',
            '|---|---:|---|---:|---:|---:|']
    for row in quality['coverage']:
        lines.append(f'| {LABELS[row["configuration"]]} | {row["concurrency"]} | {row["profile"]} | {row["objective_passed"]}/{row["objective_applicable"]} | {row["judge_scored"]}/{row["judge_eligible"]} | {fmt(row["mean_correctness"])} |')
    lines+=['',f'Judge `{judge["model"]}` completed {judge["complete"]}/{judge["unique_answers"]} unique judgments, cost estimate ${judge["actual_cost_usd"]:.4f}; {judge["quarantined_answers"]} candidate answers were withheld by the privacy screen. Identical synthetic task/answer judgments are reused. Claude sees screened task/reference/answer only; engine identity and private agent envelopes are excluded. Its rubric inspects generated code without executing it.','',
            'The small suite supports these observed checks and scores. C4 repeats eight matched quality requests per configuration in fresh engines, with identical prompt bytes to C1. Exact answer agreement is separate from correctness. Numeric agreement tables are in `quality.json`.','']
    lines+=speculation_section(cold,warm)
    diagnostic=output/'norm-diagnostic.json'
    if diagnostic.exists():
        d=read(diagnostic);lines+=['## MTP norm-convention diagnostic','',
            'A separate copied runtime/config view corrects exactly two MTP input norms to match the producer/MTPLX BF16 convention. The six packed-quantization overrides are retained and tensor files remain unchanged. The short diagnostic used DEBUG logging; its timings do not establish the final speed ranking.','',
            '| Mode | Clients | Strict checks | Accepted head tokens | Draft emits (head or context copy) | Explicit multirow head acceptance |',
            '|---|---:|---:|---:|---:|---|']
        for r in d['conditions']:
            lines.append(f'| {r["mode"]} | {r["concurrency"]} | {r["objective_passed"]}/{r["objective_total"]} | {r["accepted"]} | {r["draft_emits"]} | {r["multirow_acceptance_observed"]} |')
        lines+=['','Acceptance counts are model-head counters. Emit totals can include context-copy drafts; the explicit multirow cost logger records head verification. Examined-position denominators are retained in JSON and are not treated as every deeper proposed token.','']
    integration=output/'actual-agent-integration.json'
    if integration.exists():
        d=read(integration);lines+=['## Actual-agent tool round trip','',
            f'Status: **{d["status"]}**. Two real CLI frameworks use isolated synthetic workspaces and only their file-reading tool against the restored production MTPLX service. This is a restricted integration check, not a full-toolset/GUI test or a speed ranking.','',
            '| Framework | Tool round trip passed | Exact final fixture value | LLM requests | Requests carrying tool results |',
            '|---|---|---|---:|---:|']
        for r in d['clients']:lines.append(f'| {r["profile"]} | {r["success"]} | {r["exact_final_value"]} | {r["llm_requests"]} | {r["tool_result_requests"]} |')
        lines += ['',f'Protected configuration hashes unchanged: {d["configuration_hashes_unchanged"]}. First model-request dispatch gap: {fmt(d.get("first_dispatch_gap_s"),3)} seconds. Fixture values and raw messages remain private.','']
    lines+=['## Scope and reproducibility','',
            f'Checkpoint: `{provenance["checkpoint"]["repo"]}` at `{provenance["checkpoint"].get("revision","recorded revision")}`. `provenance.json` records runtime versions, source/config/kernel hashes and verified restoration. This post-template isolation study is separate from the historical optional-native-kernel comparison; changed prompt bytes are not pooled across those studies.','',
            'Sampled host telemetry includes compression, wired memory, allocated swap and swap movement counters where available. Allocated swap alone does not demonstrate active paging. Raw logs, full telemetry and private prompt captures stay outside Git. The public snapshots and `notebooks/Results.ipynb` contain numeric evidence only and make no network or model calls.','']
    write_once(output/'README.md','\n'.join(lines))
    return output/'README.md'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('snapshot',type=Path)
    print(build(parser.parse_args().snapshot))
