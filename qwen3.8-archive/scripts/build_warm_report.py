"""Build the three-repetition cache-enabled replay report from numeric data only."""
from pathlib import Path
import json
from scripts.build_followup_report import LABELS,fmt,write_once

SNAPSHOT='2026-11-24-warm-replication'
FILES=('measurements.json','provenance.json','summary.json','actual-agent-integration.json','README.md','throughput.png')


def build(output):
    output=Path(output);summary=json.loads((output/'summary.json').read_text());groups=summary['groups']
    data=json.loads((output/'measurements.json').read_text());trials=data['trials']
    if len(groups)!=15 or any(r['trials']!=3 for r in groups) or len(trials)!=45:
        raise ValueError('Expected the complete three-repetition warm replay')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from io import BytesIO
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True,layout='constrained')
    labels=['omlx-ar-native','omlx-mtp-native','mtplx-ar','mtplx-mtp','ollama-ar']
    names=['oMLX AR','oMLX MTP','MTPLX AR','MTPLX MTP','Ollama*']
    for c,axis in zip([1,2,4],axes):
        rows=[next(r for r in groups if r['configuration']==label and r['concurrency']==c) for label in labels]
        values=[r['median_output_tok_s'] for r in rows]
        errors=[[v-r['output_tok_s_range'][0] for v,r in zip(values,rows)],
                [r['output_tok_s_range'][1]-v for v,r in zip(values,rows)]]
        bars=axis.bar(names,values,yerr=errors,capsize=4,color=['#167d9a','#38a4b7','#ba8449','#e4ad61','#777d8c'])
        axis.bar_label(bars,fmt='%.1f',padding=4,fontsize=9);axis.set_title(str(c)+' concurrent clients')
        axis.tick_params(axis='x',labelrotation=40);axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
    axes[0].set_ylabel('Aggregate output tokens / second')
    axes[0].set_ylim(0,max(r['output_tok_s_range'][1] for r in groups)*1.18)
    fig.suptitle('Cache-enabled replay · median and observed range of 3 runs\n*Ollama uses different weights',fontsize=13)
    buffer=BytesIO();fig.savefig(buffer,format='png',dpi=180,metadata={'Software':'local-qwen-benchmark'});plt.close(fig)
    write_once(output/'throughput.png',buffer.getvalue())
    lines=['# Cache-enabled replay: three repetitions and real-agent validation','',
        'This follow-up adds two new runs to the original November 24 replay. The completed cold matrix and answer-quality study remain unchanged. Each run processes the same 16-job mixture of eight Hermes and eight OpenClaw envelopes at client concurrency 1/2/4. The engine block order rotates between runs; the original C1/C2/C4 order and cache carryover within each block are retained.','',
        '## Repeated native-chat results','',
        '| Configuration | Clients | Runs | Median output tok/s | Observed range | Median makespan (s) | Generation req/s | Queued visible TTFT (s) | Cache states by run |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in groups:
        low,high=r['output_tok_s_range'];states=', '.join(k+'='+str(v) for k,v in sorted(r['cache_states'].items()))
        lines.append(f'| {LABELS[r["configuration"]]} | {r["concurrency"]} | 3 | {fmt(r["median_output_tok_s"])} | {fmt(low)}–{fmt(high)} | {fmt(r["median_makespan_s"])} | {fmt(r["median_requests_s"],4)} | {fmt(r["median_trial_queued_ttft_s"])} | {states} |')
    lines+=['','![Three-run cache-enabled throughput](throughput.png)','',
        'Ranges are observed minima/maxima, not confidence intervals. TTFT is the median of per-trial medians and includes queueing from the fixed backlog. The request rate counts successful capped generations, rather than necessarily complete answers. Actual token counts, truncation, stream rates, input lengths, per-request cache counters, scoped speculative-decoding counters and host telemetry remain in `measurements.json`.','',
        'Cache-enabled describes the requested policy. Non-reuse and unavailable counter states are retained, and cannot be described as verified warm reuse. Native rendering and cache policies differ across engines; this is a practical deployment comparison. C1/C2/C4 are not independent cache resets.','',
        '## Serial versus batched strategy','',
        '| Strategy | Clients | Median output tok/s | Median makespan (s) |',
        '|---|---:|---:|---:|']
    for label,c in [('mtplx-mtp',1),('omlx-ar-native',4),('omlx-mtp-native',4)]:
        r=next(r for r in groups if r['configuration']==label and r['concurrency']==c)
        lines.append(f'| {LABELS[label]} | {c} | {fmt(r["median_output_tok_s"])} | {fmt(r["median_makespan_s"])} |')
    lines+=['','These are operating points for the same backlog. Consult observed cache states above before attributing the difference to scheduling or speculation alone. oMLX and MTPLX share checkpoint payloads but have different runtime dependencies. Ollama retains its installed speculative decoder and different NVFP4/MXFP8 weights.','',
        '## Restricted actual-agent rerun','']
    integration=json.loads((output/'actual-agent-integration.json').read_text())
    lines+=[f'Status: **{integration["status"]}**. Both real CLI frameworks use their sole file-reading tool on separate synthetic fixtures against restored production MTPLX. Their first model-request dispatches are synchronized by a barrier.','',
        '| Framework | Exact fixture returned | Model requests | Requests carrying tool results | Rejected tool schemas |',
        '|---|---|---:|---:|---:|']
    for row in integration['clients']:
        lines.append(f'| {row["profile"]} | {row["exact_final_value"]} | {row["llm_requests"]} | {row["tool_result_requests"]} | {row["rejected_toolsets"]} |')
    lines+=['',f'First model-request dispatch gap: {fmt(integration["first_dispatch_gap_s"]*1000,3)} ms. Protected configuration hashes unchanged: {integration["configuration_hashes_unchanged"]}. This establishes concurrent submissions and successful tool round trips; MTPLX still schedules generation serially. It is not a performance ranking, full-toolset or GUI validation.','',
        'The earlier failed probe remains in the original snapshot. OpenClaw automatically enabled Tool Search controls and implicitly granted `skills_read` alongside `read`. Run-only overrides disable Tool Search and explicitly deny `skills_read`; the relay allowlist was not loosened, and production configuration files were not edited.','',
        '## Evidence and limits','',
        'The three runs contain 45 measured conditions and 720 requests; only 30 conditions/480 requests are new. Frozen source, prompt/task hashes, request payloads, priming, runtime/checkpoint/kernel/overlay proof, complete checkpoints, host telemetry and service-restoration receipts are reconciled before export. Engine order and receipt hashes are recorded in `provenance.json`. The original frozen timing harness is reused.','',
        '[Original cold comparison and blinded Claude answer evaluation](../2026-11-24-final-comparison/README.md). No additional cloud judgments were purchased. This small accuracy suite does not establish broad accuracy superiority. Raw agent prompts, tool messages, generated answers, process paths and credential material remain outside Git.','']
    write_once(output/'README.md','\n'.join(lines));return output/'README.md'


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('snapshot',type=Path)
    print(build(parser.parse_args().snapshot))
