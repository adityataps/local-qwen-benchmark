"""Validate the original cache-enabled replay and two matched follow-up runs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from qwen_bench.host import verified_restoration
from qwen_bench.report import load_trials
from qwen_bench.workloads import digest
from scripts.export_followup_results import CONFIGURATIONS, SCHEMES, measurements, provenance, read_json, sha

RUN_IDS=('20261124-final-warm','20261124-warm-repeat-1','20261124-warm-repeat-2')


def verify_run(root):
    frozen=read_json(root/'frozen-inputs.json')
    events=[json.loads(line) for line in (root/'progress.jsonl').read_text().splitlines() if line.strip()]
    starts=[i for i,e in enumerate(events) if e.get('event')=='experiment_start']
    if not starts:raise ValueError('Missing warm experiment start')
    latest=starts[-1];start=events[latest]
    terminal=[e['event'] for e in events[latest+1:] if e.get('event') in ['timing_complete','services_restored']]
    if (frozen.get('stage')!='warm' or frozen.get('isolation_scheme')!=SCHEMES['warm']
            or start.get('stage')!='warm' or frozen.get('engines')!=start.get('engines')
            or len(frozen['engines'])!=5 or set(frozen['engines'])!=set(CONFIGURATIONS)
            or terminal!=['timing_complete','services_restored']):
        raise ValueError('Incomplete or changed warm experiment')
    receipts={p.name:read_json(p) for p in root.glob('restore-*.json')}
    if Path(start['receipt']).name not in receipts or not all(verified_restoration(v) for v in receipts.values()):
        raise ValueError('Warm restoration/config integrity is unverified')
    if (digest(read_json(root/'envelopes.private.json'))!=frozen['prompts']
            or digest(read_json(root/'tasks.json'))!=frozen['tasks']):
        raise ValueError('Warm tasks or envelopes differ from frozen inputs')
    priming={}
    trials=load_trials(root)
    for label in CONFIGURATIONS:
        rows=[t for t in trials if t['condition'].startswith('prefix-prime-'+label+'-process-')]
        if (len(rows)!=1 or rows[0].get('validated') is not True or rows[0]['requested_requests']!=2
                or rows[0]['successful_requests']!=2 or rows[0]['concurrency']!=1):
            raise ValueError('Missing or invalid prefix priming: '+label)
        priming[label]=rows[0].get('input_payload_sha256')
        if not sha(priming[label]):raise ValueError('Missing prefix priming identity')
    payloads={t['condition']:t.get('input_payload_sha256') for t in trials if t['condition'].startswith('warm-throughput-')}
    if any(not sha(value) for value in payloads.values()):raise ValueError('Missing warm request payload identity')
    rows,_=measurements(root,'warm')
    for row in rows:row['run_id']=root.name
    return frozen,provenance(root,frozen),priming,payloads,rows


def summarize(trials):
    groups=defaultdict(list)
    for trial in trials:groups[(trial['configuration'],trial['concurrency'])].append(trial)
    def med(values):
        values=[v for v in values if v is not None]
        return median(values) if values else None
    def span(values):return [min(values),max(values)]
    result=[]
    for (label,c),rows in sorted(groups.items()):
        rates=[t['aggregate_tok_s'] for t in rows];seconds=[t['makespan_s'] for t in rows]
        latency=[med([r['metrics']['ready_to_first_visible_s'] for r in t['requests']]) for t in rows]
        result.append({'configuration':label,'concurrency':c,'trials':len(rows),
            'median_output_tok_s':median(rates),'output_tok_s_range':span(rates),
            'median_makespan_s':median(seconds),'makespan_s_range':span(seconds),
            'median_requests_s':median(t['successful_requests']/t['makespan_s'] for t in rows),
            'median_trial_queued_ttft_s':med(latency),'trials_with_visible_ttft':sum(v is not None for v in latency),
            'output_tokens_range':span([t['output_tokens'] for t in rows]),
            'cache_states':dict(Counter(t['cache_state'] for t in rows)),
            'truncated_requests':sum(t['truncated_requests'] for t in rows)})
    return {'schema_version':1,'groups':result,'scope':'cache-enabled native-chat replay; observed reuse is retained per trial',
            'limitations':['Three repetitions, observed ranges rather than confidence intervals.',
                'C1/C2/C4 retain their original within-process order and cache carryover.',
                'Ollama uses different weights; server rendering and cache policies differ.',
                'No new answer-quality evaluation; see the separately completed study.']}


def export_runs(runs,output,integration=None):
    runs=[Path(p) for p in runs];output=Path(output)
    if tuple(p.name for p in runs)!=RUN_IDS or len({p.resolve() for p in runs})!=3:
        raise ValueError('Expected the original warm replay plus exactly two distinct follow-ups')
    if output.exists() or output.is_symlink():raise FileExistsError('Snapshot already exists')
    all_trials=[];baseline=None;orders=[];bindings={}
    for repeat,root in enumerate(runs):
        frozen,public,priming,payloads,rows=verify_run(root)
        identity={key:frozen[key] for key in ['source','prompts','tasks','isolation_scheme']}
        evidence=(identity,public,priming,payloads)
        if baseline is None:baseline=evidence;initial_order=frozen['engines']
        elif evidence!=baseline:raise ValueError('Warm source, runtime, workload, proof or payload identity changed')
        if frozen['engines']!=initial_order[repeat:]+initial_order[:repeat]:raise ValueError('Unexpected warm engine block order')
        for row in rows:row['repetition']=repeat
        all_trials.extend(rows);orders.append(frozen['engines'])
        bindings[root.name]={'frozen_inputs_sha256':hashlib.sha256((root/'frozen-inputs.json').read_bytes()).hexdigest(),
            'restoration_receipt_sha256':sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('restore-*.json'))}
    public={**baseline[1],'run_ids':list(RUN_IDS),'protocols':{'warm':SCHEMES['warm']},
            'engine_block_orders':orders,'run_evidence':bindings,'prompt_envelopes_sha256':baseline[0]['prompts'],
            'tasks_sha256':baseline[0]['tasks'],'original_timing_source_preserved':True}
    files={'measurements.json':{'schema_version':1,'trials':all_trials},'provenance.json':public,'summary.json':summarize(all_trials)}
    if integration is not None:
        from scripts.export_followup_results import integration_summary
        checked=integration_summary(Path(integration))
        if checked['status']!='complete':raise ValueError('The follow-up agent probe has not passed')
        files['actual-agent-integration.json']=checked
    # All evidence is validated before creating any export destination.
    output.mkdir(parents=True)
    for name,value in files.items():(output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return output


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs=3,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--integration-summary',type=Path,required=True)
    args=parser.parse_args();export_runs(args.runs,args.output,args.integration_summary)
