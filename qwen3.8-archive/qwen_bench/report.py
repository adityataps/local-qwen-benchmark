"""Load validated conditions without mixing warmup, quality and throughput samples."""
import json
from pathlib import Path
from .workloads import digest


def timing_complete(root):
    path=Path(root)/'progress.jsonl'
    if not path.exists(): return False
    for line in path.read_text().splitlines():
        try:
            if json.loads(line).get('event')=='timing_complete': return True
        except ValueError: continue
    return False


def load_trials(root):
    trials=[]
    for path in sorted(Path(root).glob('*/trial.json')):
        if '-incomplete-' in path.parent.name: continue
        value=json.loads(path.read_text())
        marker=path.parent/'complete.json'
        validated=marker.exists() and json.loads(marker.read_text()).get('trial_sha256')==digest(value)
        trials.append({**value,'condition':path.parent.name,'validated':validated})
    return trials


def primary_trials(trials):
    return [t for t in trials if t['condition'].startswith('throughput-') and t.get('validated') and t.get('valid_for_cold_comparison') and t['successful_requests']==t['requested_requests']]


def engine_label(name):
    return {'ollama-ar':'ollama (default speculation; different weights)',
            'omlx-ar-native':'oMLX AR (native kernels built)',
            'omlx-mtp-native':'oMLX MTP (native kernels; explicit norm repair)'}.get(name,name)


def append_obsidian_report(note_path, report_path, run_id, backup_path=None):
    from datetime import datetime
    import re
    note=Path(note_path)
    marker='<!-- benchmark-run: '+run_id+' -->'
    original=note.read_text()
    if marker in original: return False
    if backup_path is not None:
        backup=Path(backup_path); backup.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        if not backup.exists():
            with backup.open('x') as f: f.write(original)
    text=original
    today=datetime.now().astimezone().date().isoformat()
    if text.startswith('---\n'):
        end=text.find('\n---',4)
        if end>=0:
            text=re.sub(r'(?m)^modified:.*$',"modified: '"+today+"'",text[:end],count=1)+text[end:]
    body=Path(report_path).read_text().partition('\n')[2].lstrip()
    body=re.sub(r'(?m)^## ', '### ',body)
    text+='\n\n## Controlled remeasurement results — '+today+'\n\n'+marker+'\n\n'+body+'\n'
    if note.read_text()!=original: raise RuntimeError('Obsidian note changed during export')
    temporary=note.with_suffix(note.suffix+'.benchmark.tmp')
    temporary.write_text(text)
    if note.read_text()!=original:
        temporary.unlink(); raise RuntimeError('Obsidian note changed during export')
    temporary.replace(note)
    return True


def write_report(project, main_id, warm_id):
    from collections import defaultdict
    from statistics import median, mean
    from .workloads import objective_score
    project=Path(project); main=project/'runs'/main_id; warm=project/'runs'/warm_id
    trials=load_trials(main)
    lines=['# Qwen serving remeasurement','',
        'Primary tests replay identical pre-rendered Hermes/OpenClaw prompts over loopback. oMLX and MTPLX share tensor payloads. Ollama uses different weights (NVFP4/MXFP8) and its installed default speculative decoder, so its numbers compare practical configurations. The legacy internal ID ollama-ar does not mean speculation is disabled. Ollama header-only reuse of up to four tokens is labelled separately; longer reuse invalidates a primary trial.','',
        '## Fixed 16-request backlog','',
        '| Configuration | Concurrency | Trials | Median makespan (s) | Observed range (s) | Median output tok/s | Cache evidence |',
        '|---|---:|---:|---:|---:|---:|---|']
    grade_summary_path=main/'claude-grades/summary.json'
    grade_summary=json.loads(grade_summary_path.read_text()) if grade_summary_path.exists() else {}
    grading_complete=not grade_summary.get('errors',1) and grade_summary.get('unique_answers',0)>0 and grade_summary.get('complete')==grade_summary.get('unique_answers')
    if not timing_complete(main) or not timing_complete(warm) or not grading_complete:
        lines[2:2]=['**PARTIAL RESULTS — the full timing/evaluation pipeline has not completed.**','']
    groups=defaultdict(list)
    for t in trials:
        if t['condition'].startswith('throughput-') and t['validated']:
            groups[(t['endpoint']['label'],t['concurrency'])].append(t)
    for (label,c),values in sorted(groups.items()):
        times=[t['makespan_s'] for t in values]; rates=[t['aggregate_tok_s'] for t in values if t['aggregate_tok_s'] is not None]
        caches=', '.join(sorted({t.get('cache_evidence',{}).get('observed','unverified') for t in values}))
        rate=f'{median(rates):.2f}' if rates else 'unavailable'
        lines.append(f'| {engine_label(label)} | {c} | {len(values)} | {median(times):.2f} | {min(times):.2f}–{max(times):.2f} | {rate} | {caches} |')
    if not groups: lines.append('| No validated primary trials yet | | | | | | |')
    lines+=['','Makespan includes queueing and the terminal stream event. Output tok/s counts actual generated tokens; the performance tasks intentionally use a 512-token cap. Three repetitions support observed spread, not reliable p95 estimates.','', '## Matched single-request latency and speed','',
            '| Configuration | Prompt profile | Requests | Median input tokens | Median TTFT (s) | Median stream decode tok/s (approx.) |',
            '|---|---|---:|---:|---:|---:|']
    singles=defaultdict(list)
    for t in trials:
        if t['condition'].startswith('single-') and t['validated']:
            for r in t['requests']:
                if r['metrics']['success']: singles[(t['endpoint']['label'],r['profile'])].append(r['metrics'])
    def formatted(values,key):
        numbers=[v[key] for v in values if v.get(key) is not None]
        return f'{median(numbers):.2f}' if numbers else 'unavailable'
    for (label,profile),values in sorted(singles.items()):
        lines.append(f'| {engine_label(label)} | {profile} | {len(values)} | {formatted(values,"input_tokens")} | {formatted(values,"ttft_visible_s")} | {formatted(values,"decode_tok_s")} |')
    lines+=['','These baselines use identical synthetic task text under each envelope. Stream decode rate uses usage token counts and first/last generated chunks; provider counters and chunk gaps remain in the raw data. Queue-inclusive backlog latency is in the notebook tables.','', '## Warm-prefix chat replay','']
    warm_trials=load_trials(warm)
    for t in warm_trials:
        if t['condition'].startswith('warm-throughput-') and t['validated']:
            rate=t.get('aggregate_tok_s')
            lines.append(f'- {engine_label(t["endpoint"]["label"])}; concurrency {t["concurrency"]}: {t["makespan_s"]:.2f} s, {rate:.2f} tok/s; observed cache {t.get("cache_evidence",{}).get("observed","unverified")}.')
    lines+=['','This secondary phase uses each server’s chat rendering and prefix cache. It is a deployment comparison; prompt rendering may differ.','', '## Objective answer checks','']
    taskfile=main/'tasks.json'
    tasks={t['id']:t for t in json.loads(taskfile.read_text())['quality']} if taskfile.exists() else {}
    scores=defaultdict(list); answers={}
    for trial in trials:
        if not trial['condition'].startswith('quality-') or not trial['validated']: continue
        label=trial['endpoint']['label']; c=trial['concurrency']
        for r in trial['requests']:
            task=tasks[r['task_id']]; score=objective_score(task,r['text'])
            if score['applicable']: scores[(label,c,r['profile'])].append(score['passed'])
            answers[(label,c,r['id'])]=r
    for key,values in sorted(scores.items()):
        label,c,profile=key
        lines.append(f'- {engine_label(label)}, concurrency {c}, {profile}: {sum(values)}/{len(values)} exact/JSON checks passed.')
    lines+=['','## Claude correctness scores','']
    grade_dir=main/'claude-grades'
    if (grade_dir/'summary.json').exists():
        summary=json.loads((grade_dir/'summary.json').read_text())
        lines.append(f'Judge: {summary["model"]}; recorded cost ${summary["actual_cost_usd"]:.4f}; {summary["complete"]}/{summary["unique_answers"]} unique judgments completed; {summary.get("quarantined_answers",0)} candidate answers withheld by the local privacy screen.')
        grades=defaultdict(list)
        for item in json.loads((grade_dir/'mapping.json').read_text()):
            p=grade_dir/('grade-'+item['grade_id']+'.json')
            if p.exists():
                record=json.loads(p.read_text())
                if record.get('status')=='complete': grades[(item['engine'],item['concurrency'],item['profile'])].append(record['grade']['correctness'])
        for (label,c,profile),values in sorted(grades.items()):
            lines.append(f'- {engine_label(label)}, concurrency {c}, {profile}: mean correctness {mean(values):.2f}/4 across {len(values)} answers.')
    else: lines.append('Claude grading has not completed.')
    lines+=['','## Output agreement','']
    for left,right in [('mtplx-ar','mtplx-mtp'),('omlx-ar','mtplx-ar'),('omlx-ar','omlx-ar-native')]:
        shared=[(value,answers[(right,c,identifier)]) for (label,c,identifier),value in answers.items() if label==left and (right,c,identifier) in answers]
        if shared: lines.append(f'- {left} versus {right}: {sum(a["text"]==b["text"] for a,b in shared)}/{len(shared)} quality responses match exactly. Exact agreement is separate from correctness.')
    for label in sorted({key[0] for key in answers}):
        pairs=[(r,answers[(label,1,identifier)]) for (engine,c,identifier),r in answers.items() if engine==label and c==4 and (label,1,identifier) in answers]
        if pairs: lines.append(f'- {engine_label(label)}, concurrency 1 versus 4: {sum(a["text"]==b["text"] for a,b in pairs)}/{len(pairs)} matched quality outputs agree exactly; fresh engines and identical prompt bytes.')
    lines+=['','Full prompts, raw events, cache evidence, startup timing, host telemetry, truncation and errors remain in the local run directories. The Claude rubric inspects code; it does not execute generated code. This small synthetic suite does not establish general model accuracy.','']
    output=project/'REPORT.md'; output.write_text('\n'.join(lines))
    return output
