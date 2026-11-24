import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class IntegrationRelayTest(unittest.TestCase):
    def module(self):
        path=Path(__file__).resolve().parents[1]/'scripts/check_agent_integration.py'
        self.assertTrue(path.exists(), 'bounded integration relay missing')
        spec=importlib.util.spec_from_file_location('integration_probe',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_relay_preserves_stream_and_records_only_tool_evidence(self):
        m=self.module();bodies=[]
        class Backend(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                bodies.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')
        backend=ThreadingHTTPServer(('127.0.0.1',0),Backend)
        threading.Thread(target=backend.serve_forever,daemon=True).start()
        try:
            with m.relay(f'http://127.0.0.1:{backend.server_port}/v1','secret-fixture-value',{'read'}) as (url,evidence):
                first={'model':'qwen','tools':[{'type':'function','function':{'name':'read'}}], 'messages':[{'role':'user','content':'Read fixture'}]}
                req=urllib.request.Request(url+'/chat/completions',json.dumps(first).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req) as response:self.assertTrue(response.read().endswith(b'data: [DONE]\n\n'))
                second={**first,'messages':first['messages']+[{'role':'tool','content':'secret-fixture-value'}]}
                with urllib.request.urlopen(urllib.request.Request(url+'/chat/completions',json.dumps(second).encode(),{'Content-Type':'application/json'})) as response:response.read()
                self.assertEqual(bodies,[first,second])
                self.assertEqual(evidence['llm_requests'],2)
                self.assertEqual(evidence['tool_result_requests'],1)
                self.assertTrue(evidence['tool_result_contains_fixture'])
                self.assertFalse(evidence['first_request_contained_fixture'])
                self.assertNotIn('secret-fixture-value',json.dumps(evidence))
        finally:backend.shutdown();backend.server_close()

    def test_relay_refuses_non_loopback_target_and_extra_tools(self):
        m=self.module()
        with self.assertRaises(ValueError):
            with m.relay('https://example.com/v1','value',{'read'}):pass
        with m.relay('http://127.0.0.1:1/v1','value',{'read'}) as (url,evidence):
            body={'tools':[{'type':'function','function':{'name':'send_message'}}],'messages':[]}
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(urllib.request.Request(url+'/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}))
            self.assertEqual(evidence['llm_requests'],0)
            self.assertEqual(evidence['rejected_toolsets'],1)


if __name__=='__main__':unittest.main()
