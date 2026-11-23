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


class RawHandler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200); self.end_headers()
        if self.path=='/api/generate':
            packets=[{'response':'a','done':False},{'response':'b','done':False},{'response':'','done':True,'done_reason':'stop','prompt_eval_count':10,'eval_count':2,'eval_duration':40000000,'load_duration':1000000}]
            for packet in packets:
                self.wfile.write((json.dumps(packet)+'\n').encode()); self.wfile.flush(); time.sleep(.02)
        else:
            for text in ['a','b']:
                self.wfile.write(('data: '+json.dumps({'choices':[{'text':text,'finish_reason':None}]})+'\n\n').encode()); self.wfile.flush(); time.sleep(.02)
            self.wfile.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\ndata: [DONE]\n\n'); self.wfile.flush()


class ClientTest(unittest.TestCase):
    def test_raw_sse_and_native_ndjson_streams_have_same_text_and_usage(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),RawHandler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            for label in ['fixture','ollama-ar']:
                with tempfile.TemporaryDirectory() as d:
                    result=asyncio.run(client.run_trial({'label':label,'base_url':f'http://127.0.0.1:{server.server_port}/v1','model':'fixture'},[{'id':'x','prompt':'canonical','messages':[]}],1,Path(d)))
                    row=result['requests'][0]
                    self.assertEqual(row['text'],'ab')
                    self.assertTrue(row['answer_complete'])
                    self.assertEqual(result['output_tokens'],2)
        finally:
            server.shutdown(); server.server_close()
    def test_raw_ollama_payload_disables_template_and_pins_context(self):
        body=client.request_payload({'model':'qwen','label':'ollama-ar'}, {'prompt':'<|im_start|>system\nfull tools','messages':[], 'max_tokens':64})
        self.assertTrue(body.get('raw'), 'Ollama would wrap the canonical prompt in its own template')
        self.assertEqual(body['options']['num_ctx'],65536)
        self.assertEqual(body['prompt'],'<|im_start|>system\nfull tools')
    def test_tool_schema_is_rendered_in_normal_agent_mode(self):
        body=client.request_payload({'model':'qwen'}, {'messages':[{'role':'user','content':'Explain without tools'}], 'tools':[{'type':'function','function':{'name':'calculator','parameters':{'type':'object'}}}]})
        self.assertEqual(body['tool_choice'],'auto')
        self.assertEqual(body['tools'][0]['function']['name'],'calculator')
    def test_generation_and_complete_answer_are_distinct(self):
        self.assertTrue(callable(getattr(client,'completion_status',None)), 'completion classification missing')
        for reason in [None,'content_filter','error']:
            self.assertFalse(client.completion_status(True,None,reason,'text',True,False)['generation_success'])
        capped=client.completion_status(True,None,'length','text',True,False)
        self.assertTrue(capped['generation_success'])
        self.assertFalse(capped['answer_complete'])
        self.assertFalse(client.completion_status(True,None,'stop','',True,False)['answer_complete'])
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
