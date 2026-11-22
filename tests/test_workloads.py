import copy
import unittest
from qwen_bench import workloads


class WorkloadsTest(unittest.TestCase):
    def test_balanced_jobs_preserve_envelope_and_hide_it_from_judge(self):
        self.assertTrue(callable(getattr(workloads, 'build_jobs', None)), 'workload implementation missing')
        env = {name:{'messages':[{'role':'system','content':'PRIVATE PERSON MEMORY'}], 'tools':[{'type':'function','function':{'name':'private_tool','parameters':{'type':'object'}}}]} for name in ['hermes','openclaw']}
        before = copy.deepcopy(env)
        tasks = [{'id':f't{i}', 'prompt':f'Compute {i}+1', 'reference':str(i+1), 'kind':'exact'} for i in range(16)]
        jobs = workloads.build_jobs(env, tasks)
        self.assertEqual(sum(j['profile']=='hermes' for j in jobs), 8)
        self.assertEqual(len({j['id'] for j in jobs}),16)
        self.assertEqual(env,before)
        jobs[0]['messages'][0]['content']='changed'
        self.assertEqual(env,before)
        item = workloads.judge_item(tasks[0], {'text':'1','reasoning':'PRIVATE REASONING','endpoint':'private'})
        self.assertNotIn('PRIVATE',str(item))
        self.assertEqual(item['reference'],'1')

    def test_objective_checks_parse_json_and_reject_wrong_answers(self):
        self.assertTrue(callable(getattr(workloads, 'objective_score', None)), 'objective scoring missing')
        self.assertTrue(workloads.objective_score({'kind':'json','expected':{'total':42}}, '```json\n{"total":42}\n```')['passed'])
        self.assertFalse(workloads.objective_score({'kind':'json','expected':{'total':42}}, '{"total":41}')['passed'])
        self.assertTrue(workloads.objective_score({'kind':'exact','reference':'42'}, '42')['passed'])
        self.assertFalse(workloads.objective_score({'kind':'exact','reference':'42'}, '142')['passed'])


if __name__=='__main__':
    unittest.main()
