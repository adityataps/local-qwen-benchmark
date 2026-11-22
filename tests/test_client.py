import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from qwen_bench import client


class StreamHandler(BaseHTTPRequestHandler):
    active = 0
    peak = 0
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        with self.lock:
            type(self).active += 1
            type(self).peak = max(type(self).peak, type(self).active)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for content in ['a', 'b']:
            self.wfile.write(('data: '+json.dumps({'choices':[{'delta':{'content':content}}]})+'\n\n').encode())
            self.wfile.flush()
            time.sleep(.04)
        time.sleep(.15)
        self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\ndata: [DONE]\n\n')
        self.wfile.flush()
        with self.lock:
            type(self).active -= 1


class ClientTest(unittest.TestCase):
    def test_real_stream_preserves_first_content_and_client_queue(self):
        self.assertTrue(callable(getattr(client, 'run_trial', None)), 'stream client implementation missing')
        StreamHandler.active = StreamHandler.peak = 0
        server = ThreadingHTTPServer(('127.0.0.1', 0), StreamHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                jobs = [{'id':str(i), 'profile':'plain', 'messages':[{'role':'user','content':'test'}]} for i in range(3)]
                result = asyncio.run(client.run_trial({'base_url':f'http://127.0.0.1:{server.server_port}', 'model':'fixture'}, jobs, 1, Path(d)))
                self.assertEqual(StreamHandler.peak, 1)
                self.assertEqual(result['successful_requests'], 3)
                self.assertEqual(result['output_tokens'], 6)
                rows = result['requests']
                self.assertEqual(rows[0]['text'], 'ab')
                self.assertGreater(rows[0]['metrics']['terminal_latency_s'] - rows[0]['metrics']['content_latency_s'], .1)
                self.assertGreater(rows[1]['metrics']['client_queue_s'], .15)
                self.assertEqual(len(list(Path(d).glob('*.events.jsonl'))), 3)
        finally:
            server.shutdown()
            server.server_close()

    def test_transport_error_is_recorded_not_counted_as_success(self):
        self.assertTrue(callable(getattr(client, 'run_trial', None)), 'stream client implementation missing')
        with tempfile.TemporaryDirectory() as d:
            result = asyncio.run(client.run_trial({'base_url':'http://127.0.0.1:1','model':'fixture'}, [{'id':'x','messages':[]}], 1, Path(d)))
            self.assertEqual(result['successful_requests'], 0)
            self.assertEqual(result['requests'][0]['metrics']['success'], False)


if __name__ == '__main__':
    unittest.main()
