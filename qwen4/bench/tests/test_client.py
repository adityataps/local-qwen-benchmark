"""Tests for bench/client.py against a local fake server that speaks each runtime's wire format.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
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
    """Build an SSE response body from events, ending with [DONE] unless done=False."""
    out = "".join(f"data: {json.dumps(o)}\n\n" for o in objs)
    return out + ("data: [DONE]\n\n" if done else "")


def delta(**d):
    """One OpenAI-style streaming event carrying a delta (content, reasoning or tool calls)."""
    return {"choices": [{"delta": d, "finish_reason": None}]}


def finish(reason):
    """One OpenAI-style streaming event carrying only a finish reason."""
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
    """A fake runtime: records each request body in SEEN and replies with SCENARIO[path]."""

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
    """client.send and client.build_body against the fake runtime."""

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
        """Send a two-message request to the fake server as a runtime of this kind."""
        rt = client.Runtime(kind, self.base, "m")
        return client.send(
            rt, client.Request("agent/openclaw/s1q1", [{"role": "user", "content": "hi"}], max_tokens, "high")
        )

    # ---- openai (oMLX, MTPLX)

    def test_openai_ok(self):
        """A clean OpenAI-style stream: ok, every chunk kind, usage and timings recorded."""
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
        """The Dec 11 failure: HTTP 200, then finish_reason "error" and no tokens. Must not count as a success."""
        # Dec 11: MTPLX answered 200 and streamed finish_reason "error" with no tokens; the old harness said ok.
        SCENARIO["/v1/chat/completions"] = (200, sse(finish("error"), {"usage": {"completion_tokens": 0}}))
        r = self.run_req("mtplx")
        self.assertFalse(r.ok)
        self.assertEqual(r.error_kind, "stream")

    def test_http_error(self):
        """An HTTP error status, such as a 409, is an "http" error with the status kept."""
        SCENARIO["/v1/chat/completions"] = (409, '{"detail":"session already in flight"}')
        r = self.run_req("mtplx")
        self.assertEqual((r.error_kind, r.http_status), ("http", 409))
        self.assertIn("already in flight", r.error)

    def test_truncated_stream(self):
        """A stream that ends without [DONE] is "truncated"."""
        SCENARIO["/v1/chat/completions"] = (200, sse(delta(content="partial"), done=False))
        self.assertEqual(self.run_req("omlx").error_kind, "truncated")

    def test_empty_answer(self):
        """A complete stream with no tokens is "empty" when more than one token was allowed."""
        SCENARIO["/v1/chat/completions"] = (200, sse(finish("stop"), {"usage": {"completion_tokens": 0}}))
        self.assertEqual(self.run_req("omlx").error_kind, "empty")

    def test_prefill_one_token_is_not_empty(self):
        """A max_tokens=1 prefill request with no content is still ok: one token is all it asked for."""
        SCENARIO["/v1/chat/completions"] = (200, sse(finish("length"), {"usage": {"completion_tokens": 0}}))
        self.assertTrue(self.run_req("omlx", max_tokens=1).ok)

    def test_openai_body_fixed_sampling_per_runtime(self):
        """Each runtime gets exactly its accepted sampling fields, and the same job id gives the same seed everywhere."""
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
        """A clean Ollama stream: ok, thinking and content chunks, Ollama's options and token counts."""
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
        """Thinking "off" is sent to Ollama as think: false, and a stream without done: true is "truncated"."""
        SCENARIO["/api/chat"] = (200, json.dumps({"message": {"content": "Hi"}, "done": False}) + "\n")
        rt = client.Runtime("ollama", self.base, "m")
        r = client.send(rt, client.Request("j", [{"role": "user", "content": "hi"}], 8, "off"))
        self.assertIs(SEEN[-1]["think"], False)
        self.assertEqual(r.error_kind, "truncated")

    def test_ollama_tool_call_arguments_become_objects(self):
        """OpenAI-style string arguments are sent to Ollama as objects; other runtimes get them unchanged."""
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
        msgs = [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "g", "arguments": "not json"}}]},
        ]
        req = client.Request("j", msgs, 8, "off")
        sent = client.build_body(client.Runtime("ollama", self.base, "m"), req)["messages"]
        self.assertEqual(sent[0]["tool_calls"][0]["function"]["arguments"], {"a": 1})
        self.assertEqual(sent[0]["tool_calls"][0]["id"], "c1")
        self.assertEqual(sent[1], msgs[1])
        self.assertEqual(sent[2]["tool_calls"][0]["function"]["arguments"], "not json")
        self.assertEqual(call["function"]["arguments"], '{"a": 1}')  # the input isn't changed
        openai = client.build_body(client.Runtime("omlx", self.base, "m"), req)["messages"]
        self.assertIs(openai, msgs)

    def test_ollama_error_line(self):
        """An Ollama line with an "error" key is a "stream" error."""
        SCENARIO["/api/chat"] = (200, json.dumps({"error": "model failed to load"}) + "\n")
        self.assertEqual(self.run_req("ollama").error_kind, "stream")

    def test_connection_refused(self):
        """No server listening: an "exception" error, not a crash."""
        rt = client.Runtime("omlx", "http://127.0.0.1:9", "m")
        r = client.send(rt, client.Request("j", [], 8, "off", timeout_s=2))
        self.assertEqual(r.error_kind, "exception")


if __name__ == "__main__":
    unittest.main()
