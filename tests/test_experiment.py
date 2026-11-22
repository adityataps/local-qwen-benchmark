import copy
import unittest
from qwen_bench import experiment


class ExperimentTest(unittest.TestCase):
    def test_cold_marker_precedes_private_prefix_and_is_reproducible(self):
        self.assertTrue(callable(getattr(experiment,'isolate_jobs',None)), 'cache isolation missing')
        jobs=[{'id':'x','messages':[{'role':'system','content':'frozen system'},{'role':'user','content':'task'}]}]
        before=copy.deepcopy(jobs)
        a=experiment.isolate_jobs(jobs,3)
        b=experiment.isolate_jobs(jobs,3)
        c=experiment.isolate_jobs(jobs,4)
        self.assertEqual(a,b)
        self.assertNotEqual(a,c)
        self.assertEqual(jobs,before)
        self.assertTrue(a[0]['messages'][0]['content'].endswith('frozen system'))


if __name__=='__main__': unittest.main()
