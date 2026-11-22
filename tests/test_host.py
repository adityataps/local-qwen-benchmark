import unittest
import tempfile
from pathlib import Path
from qwen_bench import host


class HostTest(unittest.TestCase):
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
