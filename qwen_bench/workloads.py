"""Frozen agent envelopes and synthetic, reference-backed workloads."""

import copy
import hashlib
import json
import re


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def render_jobs(jobs, tokenizer):
    result=copy.deepcopy(jobs)
    words=None
    if any(job.get('cache_isolation_nonce') for job in result):
        vocab=tokenizer.get_vocab()
        # Two independently selected word tokens avoid a long common nonce prefix.
        # The second has a single-token leading-space form in the shared tokenizer.
        words=sorted(w for w in vocab if w.isascii() and w.isalpha() and 4<=len(w)<=20 and 'Ġ'+w in vocab)
        if not words: raise ValueError('Tokenizer has no audited isolation-word vocabulary')
    for job in result:
        prompt=tokenizer.apply_chat_template(job['messages'],tools=job.get('tools') or None,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        nonce=job.get('cache_isolation_nonce')
        if nonce:
            header='<|im_start|>system\n'
            if not prompt.startswith(header):
                raise ValueError('Cold isolation requires the audited Qwen system header')
            left=words[int(nonce[:16],16)%len(words)]
            right=words[int(nonce[16:32],16)%len(words)]
            prefix=f'{left} {right} <benchmark_isolation>{nonce}</benchmark_isolation>\n'
            prompt=header+prefix+prompt[len(header):]
        ids=tokenizer.encode(prompt,add_special_tokens=False)
        job.update(prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),expected_input_tokens=len(ids),token_ids_sha256=digest(ids))
    return result


def build_jobs(envelopes, tasks, limit=16):
    jobs=[]
    for i, task in enumerate(tasks[:limit]):
        profile=['hermes','openclaw'][i%2]
        env=copy.deepcopy(envelopes[profile])
        jobs.append({
            'id':profile+'-'+task['id'], 'task_id':task['id'], 'profile':profile,
            'messages':env['messages']+[{'role':'user','content':task['prompt']}],
            'tools':env.get('tools',[]), 'max_tokens':task.get('max_tokens',512),
            'envelope_sha256':digest(envelopes[profile]),
        })
    return jobs


def judge_item(task, result):
    # An explicit allowlist prevents private replay context entering the cloud request.
    return {'task':task['prompt'], 'reference':task['reference'], 'answer':result['text']}


def objective_score(task, text):
    text=text.strip()
    if text.startswith('```'):
        text=re.sub(r'^```[^\n]*\n|\n```$', '', text)
    if task['kind']=='exact':
        return {'applicable':True,'passed':text.strip()==str(task['reference']).strip()}
    if task['kind']=='json':
        try:
            passed=json.loads(text)==task['expected']
        except (ValueError,TypeError):
            passed=False
        return {'applicable':True,'passed':passed}
    return {'applicable':False,'passed':None}


def performance_tasks():
    subjects=[
        'why a first-token delay differs from output generation speed',
        'how a FIFO request queue affects interactive latency',
        'how continuous batching shares model computation across requests',
        'why a memory-bound decoder benefits from speculative decoding',
        'why throughput can improve while an individual request slows',
        'how prefix caching can confound an inference benchmark',
        'why equal output budgets can still produce unequal output lengths',
        'how to compare the makespan of two scheduling strategies',
        'why repeated trials need counterbalanced engine order',
        'how short and long prompts stress different inference phases',
        'why GPU memory pressure and swapping affect latency',
        'how to interpret aggregate tokens per second with several clients',
        'why connection closure can happen after the final content arrives',
        'why tokenization must be controlled when comparing model servers',
        'how deterministic decoding can change under floating-point batching',
        'why reference-backed correctness checks complement an LLM judge',
    ]
    return [{'id':f'perf-{i:02d}', 'prompt':f'This is synthetic benchmark task {i:02d}. Do not call tools. Write a self-contained technical explanation of {s}. Use 350 to 450 words in complete paragraphs, including one concrete numerical example. Continue until the explanation is complete.', 'reference':'Performance workload; no reference-based accuracy claim.', 'kind':'performance', 'max_tokens':512} for i,s in enumerate(subjects)]


def quality_tasks():
    tasks=[]
    math=[('17*23',391),('2**10-17',1007),('the greatest common divisor of 84 and 126',42),('the least common multiple of 18 and 24',72),('the sum of the first 20 positive integers',210),('the number of distinct permutations of the letters in LEVEL',30),('the median of 3, 9, 2, 14, 7',7),('the number of edges in a complete undirected graph with 9 vertices',36)]
    for i,(question,answer) in enumerate(math):
        tasks.append({'id':f'math-{i}', 'prompt':f'Do not use tools. Calculate {question}. Return only the integer answer.', 'reference':str(answer),'kind':'exact','max_tokens':256})
    for i in range(8):
        items=[{'sku':'A','quantity':i+2,'unit_price':7},{'sku':'B','quantity':3,'unit_price':i+4}]
        expected={'units':i+5,'total':(i+2)*7+3*(i+4),'currency':'USD'}
        tasks.append({'id':f'json-{i}','prompt':'Do not use tools. Using only these synthetic invoice items, return JSON with exactly keys units (integer total quantity), total (integer total price), and currency (USD). Items: '+json.dumps(items),'reference':json.dumps(expected,sort_keys=True),'expected':expected,'kind':'json','max_tokens':256})
    questions=[
        ('A fictional laboratory reports: Aster 12 samples, Birch 18, Cedar 10. Five Birch samples fail validation; all others pass. Which site has the most valid samples and what fraction of all valid samples are from it? Explain briefly.','Birch has 13 valid samples; total valid 35; fraction 13/35.'),
        ('Synthetic policy: requests submitted before 17:00 are processed that day; at or after 17:00 next day. Office closed weekends. A request arrives Friday 17:00. When is it processed, assuming Monday is a normal office day?','Monday. Exactly 17:00 is in the next-day rule, and weekends are closed.'),
        ('Write Python function dedupe(xs) that removes duplicates while preserving first occurrence. Inputs are hashable. Include time and space complexity and an example. Do not execute tools.','Use a set for seen and a list for output; preserve encounter order; expected O(n) time and O(n) space. Example [2,1,2,3,1] -> [2,1,3].'),
        ('Write Python function lower_bound(xs, target) for a sorted list returning the first index with value >= target, or len(xs). Explain the boundary invariant. Do not use tools.','Binary search over half-open [lo,hi); if xs[mid]<target lo=mid+1 else hi=mid; return lo. Works with empty list and duplicates; O(log n).'),
        ('Write Python function merge_intervals(intervals) for closed numeric intervals. Merge touching intervals, handle empty input, avoid changing the input list. Do not use tools.','Sort a copy; merge when next start <= current end using max end; [] -> []; O(n log n) time. [(1,3),(3,5),(8,9)] -> [(1,5),(8,9)].'),
        ('Write Python function balanced(s) to validate only bracket characters ()[]{}. Reject mismatched nesting and unmatched brackets; ignore other characters. Include 3 examples. Do not use tools.','Use stack and closing-to-opening map; fail on empty/wrong stack; return not stack. ([{}]) true, ([)] false, ( false. O(n) time/space.'),
        ('A synthetic log has two jobs ready at t=0. Job A is dispatched at t=0, first content t=1, last content t=5. Job B is dispatched at t=5, first content t=6, last content t=10. Each emits 100 tokens. Compute job B client queue, dispatch-to-first-content, ready-to-first-content, total content makespan, aggregate content tok/s.','B queue 5 s; dispatch TTFT 1 s; ready TTFT 6 s; content makespan 10 s; aggregate 200/10=20 tok/s.'),
        ('A benchmark has 5 trials per engine. Engine A mean latency 10 seconds, engine B 9.8 seconds; spread roughly 2 seconds. Does this establish B as faster? What would you report and do next?','No conclusive superiority from these summaries; report observed means/uncertainty/sample size, inspect paired data/outliers/confounds, collect more randomized or counterbalanced repeated trials; avoid unsupported significance or p95 claims.'),
    ]
    for i,(prompt,reference) in enumerate(questions):
        tasks.append({'id':f'judge-{i}','prompt':'Synthetic evaluation. '+prompt,'reference':reference,'kind':'judge','max_tokens':1024})
    return tasks
