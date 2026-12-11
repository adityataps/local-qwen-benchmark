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

    def test_measured_speculation_presented_with_separate_counter_scopes(self):
        from scripts.build_followup_report import speculation_section
        def trial(engine, counters):
            return {"configuration": engine, "concurrency": 4, "requested_requests": 16,
                    "speculation": counters}

        cold = [
            trial("omlx-mtp-native", {
                "available": True, "observed_segments": 6, "observed_request_uids": 4,
                "head_accepted": 30, "head_examined_positions": 55, "draft_emits": 34,
                "context_copy_accepted": 4, "context_copy_drafted": 6,
                "batch_activation_messages": 1, "batch_parking_messages": 0,
                "observed_multirow_verify_cycles": 0,
            }),
            trial("mtplx-mtp", {"available": True, "accepted_drafts": 10, "drafted_tokens": 25,
                               "rejected_drafts": 4, "verify_calls": 8, "mtp_depth": 3}),
            trial("mtplx-mtp", {"available": True, "accepted_drafts": 14, "drafted_tokens": 45,
                               "rejected_drafts": 6, "verify_calls": 12, "mtp_depth": 3}),
            trial("mtplx-mtp", {"available": False}),
        ]
        warm = [trial("ollama-ar", {
            "available": True, "observed_request_summaries": 15, "accepted_tokens": 60, "drafted_tokens": 83,
        })]
        report = "\n".join(speculation_section(cold, warm))
        self.assertIn("| Cold | oMLX MTP, native + norm overlay | 4 | 1/1 | 6 | 4/16 | 30/55 | 34 | 4/6 | 1/0 | 0 |",
                      report)
        self.assertIn("| Cold | MTPLX MTP depth 3 (serial) | 4 | 2/3 | 12.0 | 35.0 | 5.0 | 10.0 | 3 |",
                      report)
        self.assertIn("| Warm chat | 4 | 1/1 | 15/16 | 60/83 |", report)
        self.assertIn("last completed request visible at trial end", report)
        self.assertIn("examined positions", report)
        self.assertIn("Logger timing can leave gaps", report)


if __name__=='__main__':unittest.main()
