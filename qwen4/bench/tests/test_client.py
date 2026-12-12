"""Tests for bench/client.py against a local fake server that speaks each runtime's wire format.

python3 -m unittest discover -s bench/tests      (from qwen4/)
"""

import http.server
import json
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import client  # noqa: E402

SCENARIO = {}  # path -> what the fake server sends next; set per test
SEEN = []  # request bodies the fake server received


def sse(*objs, done=True):
    out = "".join(f"data: {json.dumps(o)}\n\n" for o in objs)
    return out + ("data: [DONE]\n\n" if done else "")


def delta(**d):
    return {"choices": [{"delta": d, "finish_reason": None}]}


def finish(reason):
    return {"choices": [{"delta": {}, "finish_reason": reason}]}


USAGE = {
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 80},
        "completion_tokens_details": {"reasoning_tokens": 1},
    }
}


class Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        status, body = SCENARIO[self.path]
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(body.encode())


class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        SEEN.clear()

    def run_req(self, kind, max_tokens=8):
        rt = client.Runtime(kind, self.base, "m")
        return client.send(
            rt, client.Request("agent/openclaw/s1q1", [{"role": "user", "content": "hi"}], max_tokens, "high")
        )

    # ---- openai (oMLX, MTPLX)

    def test_openai_ok(self):
        SCENARIO["/v1/chat/completions"] = (
            200,
            sse(delta(reasoning_content="th"), delta(content="He"), delta(content="llo"), finish("length"), USAGE),
        )
        r = self.run_req("omlx")
        self.assertTrue(r.ok, r.error)
        self.assertEqual((r.reasoning, r.content, r.finish_reason), ("th", "Hello", "length"))
        self.assertEqual([c.kind for c in r.chunks], ["reasoning", "content", "content"])
        self.assertEqual(r.usage["cached_tokens"], 80)
        t = r.timing()
        self.assertIsNotNone(t["ttft_s"])
        self.assertGreaterEqual(t["ttft_visible_s"], t["ttft_s"])
        self.assertNotIn("content", r.record())  # reply text never goes into the metrics record

    def test_mtplx_409_in_stream_is_an_error(self):
        # Dec 11: MTPLX answered 200 and streamed finish_reason "error" with no tokens; the old harness said ok.
        SCENARIO["/v1/chat/completions"] = (200, sse(finish("error"), {"usage": {"completion_tokens": 0}}))
        r = self.run_req("mtplx")
        self.assertFalse(r.ok)
        self.assertEqual(r.error_kind, "stream")

    def test_http_error(self):
        SCENARIO["/v1/chat/completions"] = (409, '{"detail":"session already in flight"}')
        r = self.run_req("mtplx")
        self.assertEqual((r.error_kind, r.http_status), ("http", 409))
        self.assertIn("already in flight", r.error)

    def test_truncated_stream(self):
        SCENARIO["/v1/chat/completions"] = (200, sse(delta(content="partial"), done=False))
        self.assertEqual(self.run_req("omlx").error_kind, "truncated")

    def test_empty_answer(self):
        SCENARIO["/v1/chat/completions"] = (200, sse(finish("stop"), {"usage": {"completion_tokens": 0}}))
        self.assertEqual(self.run_req("omlx").error_kind, "empty")

    def test_prefill_one_token_is_not_empty(self):
        SCENARIO["/v1/chat/completions"] = (200, sse(finish("length"), {"usage": {"completion_tokens": 0}}))
        self.assertTrue(self.run_req("omlx", max_tokens=1).ok)

    def test_openai_body_fixed_sampling_per_runtime(self):
        SCENARIO["/v1/chat/completions"] = (200, sse(delta(content="x"), finish("stop"), USAGE))
        self.run_req("mtplx")
        b = SEEN[-1]
        self.assertEqual((b["temperature"], b["top_p"], b["top_k"], b["reasoning_effort"]), (1.0, 0.95, 20, "high"))
        self.assertNotIn("min_p", b)  # MTPLX has no such field
        self.run_req("omlx")
        self.assertEqual(SEEN[-1]["min_p"], 0.0)
        self.assertEqual(SEEN[-1]["seed"], b["seed"])  # same job id -> same seed on every runtime

    # ---- ollama

    def test_ollama_ok(self):
        lines = [
            {"message": {"thinking": "t"}, "done": False},
            {"message": {"content": "Hi"}, "done": False},
            {"message": {}, "done": True, "done_reason": "length", "prompt_eval_count": 50, "eval_count": 2},
        ]
        SCENARIO["/api/chat"] = (200, "".join(json.dumps(x) + "\n" for x in lines))
        r = self.run_req("ollama")
        self.assertTrue(r.ok, r.error)
        self.assertEqual((r.content, r.usage["completion_tokens"], r.finish_reason), ("Hi", 2, "length"))
        b = SEEN[-1]
        self.assertEqual((b["think"], b["options"]["top_k"], b["options"]["repeat_penalty"]), ("high", 20, 1.0))

    def test_ollama_think_off_and_truncated(self):
        SCENARIO["/api/chat"] = (200, json.dumps({"message": {"content": "Hi"}, "done": False}) + "\n")
        rt = client.Runtime("ollama", self.base, "m")
        r = client.send(rt, client.Request("j", [{"role": "user", "content": "hi"}], 8, "off"))
        self.assertIs(SEEN[-1]["think"], False)
        self.assertEqual(r.error_kind, "truncated")

    def test_ollama_error_line(self):
        SCENARIO["/api/chat"] = (200, json.dumps({"error": "model failed to load"}) + "\n")
        self.assertEqual(self.run_req("ollama").error_kind, "stream")

    def test_connection_refused(self):
        rt = client.Runtime("omlx", "http://127.0.0.1:9", "m")
        r = client.send(rt, client.Request("j", [], 8, "off", timeout_s=2))
        self.assertEqual(r.error_kind, "exception")


if __name__ == "__main__":
    unittest.main()
