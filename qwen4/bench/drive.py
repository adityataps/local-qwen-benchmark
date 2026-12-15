"""Drivers: send a cell's requests at the cell's concurrency.

``workloads`` decides what to send; this module decides when. Each request is sent on its own thread with
``client.send``, so requests that should overlap really do.

    run_batches        For prefill and decode. Each batch's requests start together, and the next batch
                       starts only when all of them have finished.
    run_conversations  For the agent-shaped test. First the unmeasured primes, one conversation at a time.
                       Then up to ``concurrency`` conversations run at once, and each sends its next turn
                       only after the previous one answered.

Why conversations wait for each answer: the Dec 11 harness sent turn 2 of a session while turn 1 was
still running. MTPLX refused those with 409 "session already in flight", and the harness counted the
refusals as successes. Real agents never do this, so the benchmark doesn't either.

Both functions call ``on_result(result, role)`` as each request finishes, from the thread that sent it.
``role`` is ``"measured"`` or ``"prime"``. The caller uses it to write each result to disk at once and to
update the live status, so a run stopped partway keeps everything finished so far. Because it's called
from several threads, ``on_result`` must be safe to call concurrently.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable

from .client import Request, Result, Runtime, send
from .workloads import Conversation

OnResult = Callable[[Result, str], None]
"""The type of the ``on_result`` callback: ``(result, role) -> None``."""


def run_batches(rt: Runtime, batches: list[list[Request]], on_result: OnResult) -> list[Result]:
    """Send batches of requests, one batch at a time.

    All requests in a batch start at the same moment, each on its own thread. The function waits for every
    request in the batch to finish before starting the next batch.

    Args:
        rt: The runtime to send to.
        batches: From ``workloads.batches``.
        on_result: Called with ``(result, "measured")`` as each request finishes.

    Returns:
        Every Result, in the order the requests finished.
    """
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
    """Prime every conversation, then send their turns with at most ``concurrency`` running at once.

    Primes go one at a time, so loading the caches doesn't overlap with anything. Then ``concurrency``
    worker threads each take a conversation from a shared queue, send its turns strictly in order (each turn
    waits for the previous answer), and take the next conversation when done. So a conversation never has
    two turns in flight, and at most ``concurrency`` requests run at once.

    Args:
        rt: The runtime to send to.
        convs: From ``workloads.conversations``.
        concurrency: The most conversations to run at once.
        on_result: Called with ``(result, "prime")`` for each prime and ``(result, "measured")`` for each
            turn, as each finishes.

    Returns:
        ``(measured, primes)``: the turns' Results in the order they finished, and the primes' Results.
    """
    primes = []
    for c in convs:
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
            for turn in conv.turns:  # send blocks, so the next turn waits for this one's answer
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
