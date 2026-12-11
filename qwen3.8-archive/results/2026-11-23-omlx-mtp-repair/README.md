# oMLX MTP metadata repair validation

**Status: complete.**

These are short synthetic compatibility checks, separate from the full serving benchmark. A prepared or verified view alone does not establish successful model loading or generation.

| Mode | Concurrency | Requests | Objective checks | Drafted | Accepted | Draft counters observed in workload |
|---|---:|---:|---:|---:|---:|---|
| ar | 1 | 8/8 | 6/6 | 0 | 0 | False |
| ar | 2 | 8/8 | 6/6 | 0 | 0 | False |
| ar | 4 | 8/8 | 6/6 | 0 | 0 | False |
| mtp | 1 | 8/8 | 6/6 | 69 | 0 | True |
| mtp | 2 | 8/8 | 6/6 | 36 | 0 | True |
| mtp | 4 | 8/8 | 6/6 | 23 | 0 | True |

Restoration verified: True

Concurrency 1: 8/8 AR/MTP outputs match exactly. Agreement is separate from correctness.

Concurrency 2: 7/8 AR/MTP outputs match exactly. Agreement is separate from correctness.

Concurrency 4: 6/8 AR/MTP outputs match exactly. Agreement is separate from correctness.

Kernel/model load success alone does not establish speculative activity. Counters during a concurrency-2/4 workload do not prove simultaneous MTP decoding; absent counters alone do not establish fallback. Open-ended performance prompts are not correctness-scored and use a 128-token cap. Evidence for any attempted requests and cleanup is retained in the run directory. No cloud judge or paid API calls were made.
