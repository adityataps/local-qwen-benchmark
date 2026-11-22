"""Loopback streaming client; standard library transport, no provider SDK retries."""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.request

from .metrics import measure


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def request_payload(endpoint, job):
    payload = {
        'model': endpoint['model'], 'messages': job['messages'],
        'stream': True, 'stream_options': {'include_usage': True},
        'temperature': 0, 'top_p': 1, 'max_tokens': job.get('max_tokens', 512),
        'chat_template_kwargs': {'enable_thinking': False},
    }
    if job.get('tools'):
        payload.update(tools=job['tools'], tool_choice='none')
    payload.update(endpoint.get('extras', {}))
    return payload


def _request(endpoint, job, ready, dispatch, directory):
    events, usage, content, reasoning, tool_parts = [], {}, [], [], []
    finished = False
    finish_reason = None
    error = None
    payload = request_payload(endpoint, job)
    save_json(directory / (job['id']+'.request.json'), payload)
    request = urllib.request.Request(
        endpoint['base_url'].rstrip('/')+'/chat/completions',
        data=json.dumps(payload).encode(),
        headers={'Content-Type':'application/json', 'Authorization':'Bearer benchmark'},
    )
    raw_path = directory / (job['id']+'.events.jsonl')
    terminal = None
    try:
        with raw_path.open('w') as raw, urllib.request.urlopen(request, timeout=900) as response:
            for line in response:
                t = time.monotonic()
                value = line.decode().strip()
                if not value:
                    continue
                if value.startswith('data:'):
                    value = value[5:].strip()
                if value.startswith(':'):
                    continue
                if value == '[DONE]':
                    raw.write(json.dumps({'t':t, 'terminal':True})+'\n')
                    finished = True
                    terminal = t
                    break
                packet = json.loads(value)
                raw.write(json.dumps({'t':t, 'packet':packet}, ensure_ascii=False)+'\n')
                raw.flush()
                if packet.get('error'):
                    raise RuntimeError(str(packet['error']))
                if packet.get('usage'):
                    usage.update(packet['usage'])
                for choice in packet.get('choices', []):
                    delta = choice.get('delta') or {}
                    if choice.get('finish_reason'):
                        finish_reason = choice['finish_reason']
                    for key, kind, sink in [('content','content',content), ('reasoning_content','reasoning',reasoning), ('reasoning','reasoning',reasoning), ('tool_calls','tool',tool_parts)]:
                        if delta.get(key):
                            sink.append(delta[key])
                            events.append({'t':t, 'kind':kind})
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    closed = time.monotonic()
    terminal = terminal or closed
    success = finished and error is None and bool(events)
    row = {
        'id':job['id'], 'task_id':job.get('task_id'), 'profile':job.get('profile'),
        'text':''.join(content), 'reasoning':''.join(reasoning), 'tool_parts':tool_parts,
        'ready_s':ready, 'dispatch_s':dispatch, 'terminal_s':terminal, 'closed_s':closed,
        'events':events, 'usage':usage, 'finish_reason':finish_reason,
        'truncated':finish_reason in ('length', 'max_tokens'), 'error':error,
        'metrics':measure(events,ready,dispatch,terminal,usage,success),
    }
    save_json(directory / (job['id']+'.result.json'), row)
    return row


async def run_trial(endpoint, jobs, concurrency, output_dir):
    if concurrency < 1 or len({j['id'] for j in jobs}) != len(jobs) or not jobs:
        raise ValueError('Positive concurrency and nonempty unique job IDs required')
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError('Trial directory must be empty: '+str(directory))
    ready = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    sem = asyncio.Semaphore(concurrency)

    async def one(job):
        async with sem:
            dispatch = time.monotonic()
            return await asyncio.to_thread(_request, endpoint, job, ready, dispatch, directory)

    rows = await asyncio.gather(*(one(job) for job in jobs))
    elapsed = time.monotonic() - ready
    good = [r for r in rows if r['metrics']['success']]
    counts = [r['metrics']['output_tokens'] for r in good]
    total = sum(counts) if counts and all(isinstance(n,int) for n in counts) else None
    content_end = max((r['metrics']['ready_to_last_content_s'] or 0 for r in rows), default=0)
    overlap = 0
    for i, left in enumerate(rows):
        for right in rows[i+1:]:
            if left['events'] and right['events']:
                overlap += max(0, min(left['events'][-1]['t'],right['events'][-1]['t'])-max(left['events'][0]['t'],right['events'][0]['t']))
    result = {
        'started_utc':utc, 'endpoint':endpoint, 'concurrency':concurrency,
        'requested_requests':len(jobs), 'successful_requests':len(good),
        'makespan_s':elapsed, 'content_makespan_s':content_end,
        'successful_requests_per_min':len(good)*60/elapsed,
        'output_tokens':total, 'aggregate_tok_s':total/elapsed if total is not None else None,
        'aggregate_content_tok_s':total/content_end if total is not None and content_end else None,
        'pairwise_generated_window_overlap_s':overlap, 'requests':rows,
    }
    save_json(directory/'trial.json', result)
    return result
