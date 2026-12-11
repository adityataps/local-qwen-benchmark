import unittest
import tempfile
import json
from pathlib import Path
from qwen_bench import judge


class JudgeTest(unittest.TestCase):
    def test_grading_rejects_drifted_or_incomplete_restoration_receipts(self):
        good={'restored':True,'restore_errors':[],'config_hashes_changed':[]}
        for bad in [{**good,'config_hashes_changed':['user-config']},{**good,'restored':'yes'},{'restored':True}]:
            with self.subTest(receipt=bad),tempfile.TemporaryDirectory() as d:
                p=Path(d);(p/'restore-1.json').write_text(json.dumps(bad))
                with self.assertRaisesRegex(RuntimeError,'verified'):
                    judge.grade_run(p)

    def test_concurrent_grader_is_rejected_before_reading_key(self):
        from qwen_bench.host import exclusive_lock
        with tempfile.TemporaryDirectory() as d:
            with exclusive_lock(Path(d)/'claude-grading.lock'):
                with self.assertRaisesRegex(RuntimeError,'Another benchmark'):
                    judge.grade_run(d)
    def test_echoed_private_prose_is_quarantined_before_network(self):
        self.assertTrue(callable(getattr(judge,'screen_answer',None)), 'private prose screening missing')
        private={'hermes':{'messages':[{'role':'system','content':'Our family recovery phrase is copper river maple mountain.'}],'tools':[]}}
        self.assertFalse(judge.screen_answer('The recovery phrase is copper river maple mountain.',private,{'prompt':'Explain a queue','reference':'FIFO'}))
        self.assertTrue(judge.screen_answer('FIFO serves the oldest queued request first.',private,{'prompt':'Explain a queue','reference':'FIFO'}))
    def test_thinking_mode_follows_pinned_model_capability(self):
        self.assertTrue(callable(getattr(judge,'thinking_config',None)), 'model capability handling missing')
        self.assertEqual(judge.thinking_config({'thinking':{'types':{'disabled':{'supported':False},'between_tools':{'supported':True}}}}), {'type':'between_tools'})
        with self.assertRaises(ValueError): judge.thinking_config({})

    def test_cost_reservation_cannot_exceed_ceiling(self):
        self.assertTrue(callable(getattr(judge,'Budget',None)), 'judge budget missing')
        b=judge.Budget(0.01, spent=0)
        self.assertAlmostEqual(b.reserve(1000,500), .007)
        with self.assertRaises(ValueError): b.reserve(1000,500)

    def test_payload_is_blind_and_redacts_incidental_secrets(self):
        self.assertTrue(callable(getattr(judge,'prepare_item',None)), 'judge item sanitizer missing')
        task={'prompt':'Compute 2+2','reference':'4'}
        item=judge.prepare_item(task,{'text':'4 user@example.com 192.168.0.103 /Users/person/.env','messages':[{'content':'PRIVATE MEMORY'}], 'engine':'mtplx'})
        self.assertNotIn('PRIVATE',str(item))
        self.assertNotIn('mtplx',str(item))
        self.assertNotIn('user@example.com',str(item))
        self.assertNotIn('192.168',str(item))

    def test_partial_or_out_of_range_grades_are_rejected(self):
        self.assertTrue(callable(getattr(judge,'validate_grade',None)), 'judge validation missing')
        for bad in [{'correctness':4},{'correctness':9,'instruction_following':2,'reason':'x'}]:
            with self.assertRaises(ValueError): judge.validate_grade(bad)
        self.assertEqual(judge.validate_grade({'correctness':4,'instruction_following':3,'reason':'Supported by reference'})['correctness'],4)


if __name__=='__main__': unittest.main()
