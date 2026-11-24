import unittest
import tempfile
from pathlib import Path
import json
import subprocess
import sys
import plistlib
import os
from unittest.mock import patch
from qwen_bench import host


class HostTest(unittest.TestCase):
    def test_native_label_selects_its_own_environment(self):
        with tempfile.TemporaryDirectory() as d:
            baseline=Path(d)/'baseline'; native=Path(d)/'native'
            for runtime in [baseline,native]:
                (runtime/'bin').mkdir(parents=True)
                for name in ['python','omlx']: (runtime/'bin'/name).touch()
            with patch.dict(os.environ,{'BENCH_OMLX_VENV':str(baseline),'BENCH_OMLX_NATIVE_VENV':str(native)}):
                self.assertTrue(host.omlx_venv('omlx-ar-native').samefile(native))
                self.assertTrue(host.omlx_venv('omlx-mtp-native').samefile(native))
                self.assertTrue(host.omlx_venv('omlx-ar').samefile(baseline))
    def test_explicit_omlx_environment_must_be_complete_before_selection(self):
        self.assertTrue(callable(getattr(host,'omlx_venv',None)), 'isolated oMLX runtime selection missing')
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,{'BENCH_OMLX_VENV':d}):
            with self.assertRaises(FileNotFoundError): host.omlx_venv()
            (Path(d)/'bin').mkdir()
            for name in ['python','omlx']: (Path(d)/'bin'/name).touch()
            self.assertTrue(host.omlx_venv().samefile(d))
    def test_restore_emits_bootstrap_for_user_domain_not_gui_domain(self):
        with tempfile.TemporaryDirectory() as d:
            plist=Path(d)/'gateway.plist'; plist.write_bytes(plistlib.dumps({'Label':'gateway'}))
            receipt=Path(d)/'receipt.json'
            receipt.write_text(json.dumps({'services':[{'label':'gateway','loaded':True,'plist':str(plist),'domain':'user/501','target':'user/501/gateway'}],'frozen':[],'config_hashes':{}}))
            emitted=[]
            def launchctl_boundary(args, **kwargs):
                emitted.append(args)
                return subprocess.CompletedProcess(args,1 if args[1]=='print' else 0,stdout='',stderr='')
            with patch.object(host,'command',side_effect=launchctl_boundary): host.restore(receipt)
            self.assertIn(['/bin/launchctl','bootstrap','user/501',str(plist)],emitted)
            self.assertFalse(any(args[:3]==['/bin/launchctl','bootstrap','gui/501'] for args in emitted))
    def test_restore_retains_service_launchd_domain(self):
        receipt={'services':[{'label':'gateway','loaded':True,'plist':'/gateway.plist','domain':'user/501','target':'user/501/gateway'}],'frozen':[]}
        actions=host.restoration_actions(receipt)
        self.assertEqual(actions.get('bootstrap_commands'),[['/bin/launchctl','bootstrap','user/501','/gateway.plist']])
    def test_recovery_stops_recorded_benchmark_group_before_restoring(self):
        process=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],start_new_session=True)
        try:
            with tempfile.TemporaryDirectory() as d:
                receipt=Path(d)/'restore.json'
                receipt.write_text(json.dumps({'services':[],'frozen':[],'config_hashes':{},'engines':[{'pid':process.pid,'pgid':process.pid,'start':host.pid_start(process.pid)}]}))
                host.restore(receipt)
                self.assertIsNotNone(process.poll(),'recovery left detached benchmark engine alive')
        finally:
            if process.poll() is None: process.terminate()
            process.wait(timeout=3)
    def test_second_experiment_cannot_acquire_the_same_host_lock(self):
        self.assertTrue(callable(getattr(host,'exclusive_lock',None)), 'host concurrency lock missing')
        with tempfile.TemporaryDirectory() as d:
            with host.exclusive_lock(Path(d)/'lock'):
                with self.assertRaises(RuntimeError):
                    with host.exclusive_lock(Path(d)/'lock'): pass

    def test_restore_uses_originally_loaded_services_only(self):
        self.assertTrue(callable(getattr(host,'restoration_actions',None)), 'restoration implementation missing')
        receipt={'services':[{'label':'mtplx','loaded':True,'plist':'/a.plist'},{'label':'ollama','loaded':False,'plist':'/b.plist'}], 'frozen':[{'pid':123,'start':'Sun Nov 22 10:00:00 2026'}]}
        actions=host.restoration_actions(receipt)
        self.assertEqual(actions['bootstrap'], ['/a.plist'])
        self.assertEqual(actions['resume'], [{'pid':123,'start':'Sun Nov 22 10:00:00 2026'}])


if __name__=='__main__': unittest.main()
