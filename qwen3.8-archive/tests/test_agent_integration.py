import importlib.util
import json
import stat
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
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

    def test_hermes_exposes_and_authorizes_only_the_reader(self):
        class FileAgent:
            def __init__(self, **kwargs):
                self.options = kwargs
                self.valid_tool_names = {'read_file', 'write_file', 'patch', 'tool_search'}
                self.tools = [{'type': 'function', 'function': {'name': name}}
                              for name in self.valid_tool_names]

        agent = self.module().build_hermes_agent('http://127.0.0.1:1234/v1', Path('/tmp/input.json'), FileAgent)
        self.assertEqual([tool['function']['name'] for tool in agent.tools], ['read_file'])
        self.assertEqual(agent.valid_tool_names, {'read_file'})
        self.assertEqual(agent.options['fallback_model'], {})

    def test_openclaw_command_has_existing_private_state_and_single_local_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            args = self.module().openclaw_command('http://127.0.0.1:1234/v1', workspace / 'input.json')
            state = Path(args[args.index('--state-dir') + 1])
            self.assertTrue(state.is_dir())
            self.assertEqual(state.parent, workspace)
            self.assertEqual(stat.S_IMODE(state.stat().st_mode), 0o700)
            override = json.loads(args[args.index('--config-override') + 1])
            primary = args[args.index('--model') + 1]
            self.assertEqual(primary, 'benchmarklocal/qwen3.8-flash-next-mtplx')
            self.assertEqual(override['agents']['defaults']['model'], {'primary': primary, 'fallbacks': []})
            self.assertEqual(override['models']['providers']['benchmarklocal']['baseUrl'], 'http://127.0.0.1:1234/v1')
            # Tool Search otherwise adds dispatch/search/describe schemas despite allow=['read'].
            self.assertEqual(override['tools'], {'allow': ['read'], 'deny': ['skills_read'], 'toolSearch': False})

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
                evidence = m.relay_outcome(evidence)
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
            evidence = m.relay_outcome(evidence)
            self.assertEqual(evidence['llm_requests'],0)
            self.assertEqual(evidence['rejected_toolsets'],1)


class IntegrationReceiptsTest(unittest.TestCase):
    def setUp(self):
        self.m = IntegrationRelayTest().module()
        guard = patch.object(self.m.subprocess, 'Popen', side_effect=AssertionError('no external agents in CPU tests'))
        guard.start()
        self.addCleanup(guard.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name)
        self.root = self.project / 'runs/probe'
        self.path = self.root / 'summary.json'
        self.pipeline = self.project / 'pipeline-status.json'
        self.pipeline.write_text(json.dumps({'status': 'complete', 'main_run_id': 'main', 'warm_run_id': 'warm'}))
        for run_id in ('main', 'warm'):
            directory = self.project / 'runs' / run_id
            directory.mkdir(parents=True)
            (directory / 'restore-cpu.json').write_text(json.dumps({
                'restored': True, 'restore_errors': [], 'config_hashes_changed': [],
            }))
        self.config = {'config_hashes': {'/Users/studio/.hermes/config.yaml': 'a' * 64,
                                         '/Users/studio/.openclaw/openclaw.json': 'b' * 64}}
        self.tool_roundtrip = True
        self.openclaw_ok = True

    def launch(self, profile, url, fixture):
        value = json.loads(fixture.read_text())['result']
        payload = {'messages': [{'role': 'user', 'content': 'Read the synthetic fixture'}]}
        def post():
            request = urllib.request.Request(url + '/chat/completions', json.dumps(payload).encode(),
                                             {'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=5) as response:
                response.read()
        post()
        if self.tool_roundtrip:
            payload['messages'].append({'role': 'tool', 'content': value})
            post()
        if profile == 'hermes':
            (fixture.parent / 'result.private.json').write_text(json.dumps({'final_response': value}))
        else:
            (fixture.parent / 'stdout.private.log').write_text(json.dumps({
                'final': value, 'ok': self.openclaw_ok, 'status': 'ok' if self.openclaw_ok else 'error',
            }))
        return 0, False

    def run_probe(self, after=None, launcher=None):
        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{}')
        with ThreadingHTTPServer(('127.0.0.1', 0), Backend) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(self.m, 'BACKEND', f'http://127.0.0.1:{server.server_port}/v1', create=True), patch.object(
                        self.m, 'launch_client', launcher or self.launch, create=True), patch(
                        'qwen_bench.host.snapshot', side_effect=[self.config, self.config if after is None else after]):
                    return self.m.run(self.project, 'probe')
            finally:
                server.shutdown()
                thread.join()

    def test_saved_success_is_recomputed_and_bound_to_source_receipts(self):
        saved = self.run_probe()
        self.assertEqual(saved['status'], 'complete')
        self.assertEqual(self.m.verify_saved_integration(self.project, self.path), saved)
        for row in saved['clients']:
            self.assertEqual((row['llm_requests'], row['tool_result_requests']), (2, 1))
        self.assertNotIn('/Users/', self.path.read_text())
        protected = self.root / 'configuration-after.private.json'
        original = protected.read_bytes()
        protected.write_bytes(original + b' ')
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)
        protected.write_bytes(original)
        fixture = self.root / 'hermes/input.json'
        actual = fixture.read_text()
        self.assertNotIn(json.loads(actual)['result'], self.path.read_text())
        fixture.write_text(json.dumps({'result': 'forged'}))
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)
        fixture.write_text(actual)
        launch = self.root / 'openclaw/launch.private.json'
        launch.write_text(json.dumps({**json.loads(launch.read_text()), 'returncode': 1}))
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)

    def test_raw_exit_timeout_relay_and_framework_failures_cannot_pass(self):
        self.run_probe()
        workspace = self.root / 'hermes'
        launch = workspace / 'launch.private.json'
        relay = workspace / 'relay.private.json'
        final = workspace / 'result.private.json'
        launch_record = json.loads(launch.read_bytes())
        relay_record = json.loads(relay.read_bytes())
        result = json.loads(final.read_bytes())
        first, second = relay_record['requests']
        mutations = (
            (launch, {**launch_record, 'returncode': 1}),
            (launch, {**launch_record, 'timed_out': True}),
            (relay, {**relay_record, 'requests': [{**first, 'contains_fixture': True}, second]}),
            (relay, {**relay_record, 'requests': [first, second, {'allowed': False}]}),
            (relay, {**relay_record, 'requests': [first, {**second, 'fixture_in_tool_result': False}]}),
            (final, {**result, 'final_response': 'result: ' + result['final_response']}),
            (final, {**result, 'completed': False, 'failed': True}),
        )
        for path, raw in mutations:
            with self.subTest(path=path.name, raw=raw):
                original = path.read_bytes()
                try:
                    path.write_text(json.dumps(raw))
                    row, _ = self.m.read_client(self.root, 'hermes')
                    self.assertFalse(row['success'])
                    with self.assertRaises(ValueError):
                        self.m.verify_saved_integration(self.project, self.path)
                finally:
                    path.write_bytes(original)

    def test_openclaw_evaluates_the_terminal_result_in_prefixed_stdout(self):
        ok = {'status': 'ok', 'ok': True, 'final': 'old value'}
        error = {'status': 'error', 'ok': False, 'final': ''}
        log = 'Earlier diagnostic: ' + json.dumps(ok) + '\n' + json.dumps(error, indent=2) + '\n'
        self.assertEqual(self.m.json_result(log), error)

    def test_binds_current_completed_pipeline_and_rejects_missing_snapshot(self):
        self.run_probe()
        old = self.pipeline.read_bytes()
        self.pipeline.write_bytes(old + b' ')
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)
        self.pipeline.write_bytes(old)
        (self.root / 'configuration-after.private.json').unlink()
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)

    def test_single_request_without_tool_result_cannot_be_promoted(self):
        self.tool_roundtrip = False
        saved = self.run_probe()
        self.assertEqual(self.m.verify_saved_integration(self.project, self.path)['status'], 'failed')
        for client in saved['clients']:
            self.assertTrue(client['exact_final_value'])
            self.assertFalse(client['success'])
            client.update(success=True, llm_requests=2, tool_result_requests=1, tool_result_contains_fixture=True)
        saved['status'] = 'complete'
        self.path.write_text(json.dumps(saved))
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)

    def test_framework_reported_error_is_a_verified_negative_outcome(self):
        self.openclaw_ok = False
        self.run_probe()
        saved = self.m.verify_saved_integration(self.project, self.path)
        self.assertTrue(saved['configuration_hashes_unchanged'])
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual([r['success'] for r in saved['clients']], [True, False])

    def test_launch_exception_retains_after_snapshot_and_negative_result(self):
        def missing(*args):
            raise PermissionError('fake unexecutable client')
        saved = self.run_probe(launcher=missing)
        self.assertTrue((self.root / 'configuration-after.private.json').is_file())
        self.assertEqual(self.m.verify_saved_integration(self.project, self.path), saved)
        self.assertEqual(saved['status'], 'failed')
        self.assertTrue(saved['configuration_hashes_unchanged'])
        self.assertEqual([r['returncode'] for r in saved['clients']], [None, None])

    def test_unexpected_worker_error_still_snapshots_protected_state(self):
        with patch.object(self.m, 'run_client', side_effect=RuntimeError('unexpected worker error'), create=True):
            with self.assertRaises(RuntimeError):
                self.run_probe()
        self.assertTrue((self.root / 'configuration-after.private.json').is_file())
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)

    def test_failed_after_snapshot_cannot_certify_unchanged_state(self):
        with self.assertRaises(OSError):
            self.run_probe(after=OSError('unreadable protected configuration'))
        self.assertIsNone(json.loads(self.path.read_bytes())['configuration_hashes_unchanged'])
        with self.assertRaises(ValueError):
            self.m.verify_saved_integration(self.project, self.path)

    def test_run_id_must_keep_control_artifacts_in_the_private_run_tree(self):
        with self.assertRaises(ValueError):
            with patch('qwen_bench.host.snapshot', return_value=self.config), patch.object(
                    self.m, 'run_client', side_effect=AssertionError('invalid destination')):
                self.m.run(self.project, '../escaped')
        self.assertFalse((self.project / 'escaped').exists())

    def test_changed_and_unknown_protected_state_block_reuse(self):
        config = self.config
        cases = [
            ('changed', config, {'config_hashes': {**config['config_hashes'],
                        '/Users/studio/.openclaw/openclaw.json': 'c' * 64}}, False),
            ('empty', {'config_hashes': {}}, {'config_hashes': {}}, None),
            ('incomplete', {'config_hashes': {'/Users/studio/.hermes/config.yaml': 'a' * 64}},
             {'config_hashes': {'/Users/studio/.hermes/config.yaml': 'a' * 64}}, None),
        ]
        for run_id, before, after, recorded in cases:
            with self.subTest(run_id=run_id):
                run_root = self.project / 'runs' / run_id
                with patch('qwen_bench.host.snapshot', side_effect=[before, after]), patch.object(
                        self.m, 'run_client', return_value=None):
                    with self.assertRaises(ValueError):
                        self.m.run(self.project, run_id)
                self.assertTrue((run_root / 'configuration-after.private.json').is_file())
                summary_path = run_root / 'summary.json'
                self.assertIs(json.loads(summary_path.read_bytes())['configuration_hashes_unchanged'], recorded)
                with self.assertRaises(ValueError):
                    self.m.verify_saved_integration(self.project, summary_path)


if __name__=='__main__':unittest.main()
