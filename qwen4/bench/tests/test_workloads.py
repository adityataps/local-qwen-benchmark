"""Tests for bench/workloads.py and bench/drive.py, on synthetic input files (never private/).

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import http.server
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import client, drive, workloads  # noqa: E402


def agent_jobs(prefix_len=3):
    """4 sessions x 3 questions, shaped like capture/make_jobs.py output."""
    jobs = []
    for s in range(1, 5):
        history = [{"role": "system", "content": "sys"}] + [
            {"role": "user", "content": f"s{s} part {i}"} for i in range(prefix_len - 1)
        ]
        for q in range(1, 4):
            jobs.append(
                {
                    "id": f"s{s}q{q}",
                    "session": f"s{s}",
                    "size": "25K",
                    "prompt_tokens": 100,
                    "prefix_messages": prefix_len,
                    "messages": history + [{"role": "user", "content": f"question {q}"}],
                }
            )
    jobs.sort(key=lambda j: (j["id"][-1], j["session"]))  # make_jobs interleaves like this
    return {"tools": [{"type": "function", "function": {"name": "t", "description": "d"}}], "jobs": jobs}


class WorkloadsTest(unittest.TestCase):
    """workloads.py on made-up input files written to a temporary folder."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        files = {
            "prefill": {
                "prompts": [
                    {"size": s, "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": s}]}
                    for s in workloads.SIZES
                ]
            },
            "decode": {
                "prompts": [
                    {"id": f"d{i:02d}", "messages": [{"role": "user", "content": f"decode {i}"}]} for i in range(12)
                ]
            },
            "openclaw": agent_jobs(),
            "hermes": agent_jobs(),
        }
        cls.saved = dict(workloads.INPUTS)
        for name, data in files.items():
            (d / f"{name}.json").write_text(json.dumps(data))
            workloads.INPUTS[name] = d / f"{name}.json"
        workloads._load.cache_clear()

    @classmethod
    def tearDownClass(cls):
        workloads.INPUTS.update(cls.saved)
        workloads._load.cache_clear()
        cls.tmp.cleanup()

    def test_inputs_check(self):
        """check_inputs finds nothing wrong with well-formed input files."""
        self.assertEqual(workloads.check_inputs(), [])

    def test_cell_counts_and_names_unique(self):
        """Each phase has the expected number of cells, and every cell name is unique."""
        for phase, n in (("prefill", 12), ("decode", 6), ("agent", 12)):
            cs = workloads.cells(phase)
            self.assertEqual(len(cs), n)
            self.assertEqual(len({c.name for c in cs}), n)

    def test_prefill_batches_cold_and_deterministic(self):
        """Prefill: the right batch shape, a unique cold tag per request, the same on every runtime, new each repetition."""
        for cell in workloads.cells("prefill"):
            bs = workloads.batches(cell, rep=1)
            self.assertEqual([len(b) for b in bs], [cell.concurrency] * workloads.ROUNDS[cell.concurrency])
            reqs = [r for b in bs for r in b]
            self.assertEqual(len(reqs), 4)
            firsts = [r.messages[0]["content"] for r in reqs]
            self.assertEqual(len(set(firsts)), 4)  # every request has its own cold tag
            self.assertTrue(all(f.startswith("[bench-nonce ") for f in firsts))
            self.assertTrue(all(r.max_tokens == 1 and r.thinking == "off" for r in reqs))
        a = workloads.batches(workloads.cells("prefill")[0], rep=1)
        b = workloads.batches(workloads.cells("prefill")[0], rep=1)
        c = workloads.batches(workloads.cells("prefill")[0], rep=2)
        self.assertEqual(a[0][0].messages, b[0][0].messages)  # same on every runtime
        self.assertNotEqual(a[0][0].messages, c[0][0].messages)  # different across repetitions

    def test_decode_distinct_prompts_in_a_cell(self):
        """Decode: no two requests in a cell share a prompt, and each has the cell's reply cap and thinking level."""
        for cell in workloads.cells("decode"):
            reqs = [r for b in workloads.batches(cell, rep=1) for r in b]
            self.assertEqual(len({r.messages[-1]["content"] for r in reqs}), len(reqs))
            self.assertTrue(all(r.max_tokens == workloads.MAX_TOKENS and r.thinking == cell.thinking for r in reqs))

    def test_agent_conversations(self):
        """Agent: turn order, session headers (both agents), turn tags, the prime matching the history, inputs unchanged."""
        oc = [c for c in workloads.cells("agent") if c.envelope == "openclaw"][0]
        he = [c for c in workloads.cells("agent") if c.envelope == "hermes"][0]
        convs = workloads.conversations(oc, rep=1)
        self.assertEqual([c.session for c in convs], ["s1", "s2", "s3", "s4"])
        for conv in convs:
            self.assertEqual(
                [t.job_id.rsplit("/", 1)[1] for t in conv.turns], [f"{conv.session}q{i}" for i in (1, 2, 3)]
            )
            hdr = conv.prime.headers["x-session-affinity"]
            self.assertTrue(all(t.headers == {"x-session-affinity": hdr} for t in conv.turns))
            self.assertTrue(conv.turns[0].messages[3]["content"].startswith("[turn "))
            self.assertEqual(conv.prime.messages[:3], conv.turns[0].messages[:3])  # prime = the shared history
        self.assertEqual(len({c.prime.headers["x-session-affinity"] for c in convs}), 4)
        he_convs = workloads.conversations(he, 1)
        self.assertTrue(all(set(c.prime.headers) == {"x-session-affinity"} for c in he_convs))
        self.assertTrue(all(t.headers == c.prime.headers for c in he_convs for t in c.turns))
        self.assertNotEqual(he_convs[0].prime.headers, convs[0].prime.headers)  # each cell has its own values
        # the input data is not modified
        self.assertEqual(workloads._load("openclaw")["jobs"][0]["messages"][3]["content"], "question 1")


# ---------------------------------------------------------------- drivers, against a slow fake server

LOG = []  # (event, session, t)
LOG_LOCK = threading.Lock()


class Slow(http.server.BaseHTTPRequestHandler):
    """A fake runtime that takes 50 ms per request and logs when each starts and ends."""

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sess = self.headers.get("x-session-affinity") or body["messages"][-1]["content"]
        with LOG_LOCK:
            LOG.append(("start", sess, time.time()))
        time.sleep(0.05)
        with LOG_LOCK:
            LOG.append(("end", sess, time.time()))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        out = {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
        self.wfile.write(f"data: {json.dumps(out)}\n\ndata: [DONE]\n\n".encode())


class DriveTest(WorkloadsTest):
    """drive.py against the slow fake runtime, checking what overlapped."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.rt = client.Runtime("omlx", f"http://127.0.0.1:{cls.srv.server_address[1]}", "m")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        super().tearDownClass()

    def setUp(self):
        LOG.clear()

    def test_conversations_in_order_and_bounded(self):
        """Primes go first; no conversation ever has two turns in flight; at most N run at once."""
        cell = [c for c in workloads.cells("agent") if c.envelope == "openclaw" and c.concurrency == 2][0]
        seen = []
        measured, primes = drive.run_conversations(
            self.rt, workloads.conversations(cell, 1), 2, lambda r, role: seen.append(role)
        )
        self.assertEqual((len(measured), len(primes)), (12, 4))
        self.assertTrue(all(r.ok for r in measured + primes))
        self.assertEqual(seen[:4], ["prime"] * 4)  # all priming first
        inflight, per_session, peak = 0, {}, 0
        for ev, sess, _ in sorted(LOG[8:], key=lambda e: e[2]):  # skip the 4 primes (start+end each)
            d = 1 if ev == "start" else -1
            inflight += d
            per_session[sess] = per_session.get(sess, 0) + d
            peak = max(peak, inflight)
            self.assertLessEqual(per_session[sess], 1, "a session had two turns in flight")
        self.assertEqual(peak, 2)

    def test_batches_wait_for_each_other(self):
        """A batch starts only after every request of the previous batch has finished."""
        cell = [c for c in workloads.cells("decode") if c.concurrency == 2][0]
        drive.run_batches(self.rt, workloads.batches(cell, 1), lambda r, role: None)
        ev = sorted(LOG, key=lambda e: e[2])
        first_end = max(t for e, _, t in ev[:4] if e == "end")
        second_start = min(t for e, _, t in ev[4:] if e == "start")
        self.assertEqual([e for e, _, _ in ev[:4]].count("end"), 2)
        self.assertGreaterEqual(second_start, first_end)


if __name__ == "__main__":
    unittest.main()
