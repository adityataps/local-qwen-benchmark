"""Drivers: send a cell's requests at the cell's concurrency.

  run_batches         prefill / decode: each batch's requests start together; the next batch starts when all
                      of them have finished.
  run_conversations   agent: up to `concurrency` conversations at once. A conversation sends its next turn only
                      after the previous one answered (the Dec 11 harness sent turn 2 of a session while turn 1
                      was still running, which MTPLX refused with 409). Priming runs first, one conversation at a
                      time, and is not measured.

`on_result(result, role)` is called from the sending thread as each request finishes (role: "measured" or
"prime"), so the caller can write it to disk and update live status immediately.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable

from .client import Request, Result, Runtime, send
from .workloads import Conversation

OnResult = Callable[[Result, str], None]


def run_batches(rt: Runtime, batches: list[list[Request]], on_result: OnResult) -> list[Result]:
    results: list[Result] = []
    lock = threading.Lock()

    def one(req: Request):
        r = send(rt, req)
        with lock:
            results.append(r)
        on_result(r, "measured")

    for batch in batches:
        threads = [threading.Thread(target=one, args=(req,)) for req in batch]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    return results


def run_conversations(
    rt: Runtime, convs: list[Conversation], concurrency: int, on_result: OnResult
) -> tuple[list[Result], list[Result]]:
    """Returns (measured, primes)."""
    primes = []
    for c in convs:  # sequential and unmeasured
        r = send(rt, c.prime)
        primes.append(r)
        on_result(r, "prime")

    todo: queue.Queue[Conversation] = queue.Queue()
    for c in convs:
        todo.put(c)
    results: list[Result] = []
    lock = threading.Lock()

    def worker():
        while True:
            try:
                conv = todo.get_nowait()
            except queue.Empty:
                return
            for turn in conv.turns:  # strictly in order: the next turn waits for this one's answer
                r = send(rt, turn)
                with lock:
                    results.append(r)
                on_result(r, "measured")

    threads = [threading.Thread(target=worker) for _ in range(min(concurrency, len(convs)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, primes
