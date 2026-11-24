import importlib.util
from pathlib import Path
import unittest


class FollowupReportTest(unittest.TestCase):
    def test_repeated_trials_report_medians_and_observed_range(self):
        path=Path(__file__).resolve().parents[1]/'scripts/build_followup_report.py'
        self.assertTrue(path.exists(),'numeric report builder missing')
        spec=importlib.util.spec_from_file_location('followup_report',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        rows=[{'makespan_s':4.,'aggregate_tok_s':40.,'successful_requests':16},
              {'makespan_s':6.,'aggregate_tok_s':26.6666666667,'successful_requests':16},
              {'makespan_s':100.,'aggregate_tok_s':1.6,'successful_requests':16}]
        result=module.summarize(rows)
        self.assertEqual(result['trials'],3)
        self.assertEqual(result['makespan'],6.)
        self.assertEqual(result['range'],(4.,100.))
        self.assertAlmostEqual(result['tok_s'],26.6666666667)
        self.assertAlmostEqual(result['req_s'],2.6666666667)


if __name__=='__main__':unittest.main()
