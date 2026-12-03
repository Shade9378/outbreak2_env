import unittest
import tempfile
import copy
import json
from pathlib import Path
from tools.compare_live_policies import aggregate,write_report,evaluation_task,evaluation_methods


class ComparisonTests(unittest.TestCase):
    def test_screening_omits_random_but_regular_evaluation_keeps_baseline(self):
        self.assertEqual(evaluation_methods('ppo','argmax',True),['ppo_argmax'])
        self.assertEqual(evaluation_methods('ppo','both'),['ppo_sample','ppo_argmax','random'])
        self.assertEqual(evaluation_methods('ppo','argmax'),['ppo_argmax','random'])

    def test_task_transfer_changes_only_explicit_objective_without_mutating_source(self):
        task=dict(kind='reach_location',name='short')
        checkpoint=dict(configuration=dict(environment=dict(learning_objective=dict(task=task,gamma=.95))),
                        interface=dict(learning_objective=dict(task=task,gamma=.95),action_catalog={'hash':'unchanged'}))
        original=copy.deepcopy(checkpoint)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'task.json';path.write_text(json.dumps(dict(kind='reach_location',name='door')))
            settings,interface=evaluation_task(checkpoint,path)
        self.assertEqual(checkpoint,original)
        self.assertEqual(settings['environment']['learning_objective']['task']['name'],'door')
        self.assertEqual(interface['learning_objective']['task']['name'],'door')
        self.assertEqual(interface['action_catalog'],original['interface']['action_catalog'])
        self.assertEqual(interface['learning_objective']['gamma'],.95)

    def test_censoring_stays_separate_from_failure_and_mean_is_per_policy(self):
        rows=[dict(method='ppo',success=False,failure=False,truncated=True,game_seconds=20,decisions=100,**{'return':0}),
              dict(method='random',success=False,failure=True,truncated=False,game_seconds=5,decisions=30,**{'return':-1})]
        result=aggregate(rows)
        self.assertEqual(result['ppo']['failures'],0)
        self.assertEqual(result['ppo']['censored'],1)
        self.assertEqual(result['random']['failures'],1)
        self.assertEqual(result['random']['mean_return'],-1)

    def test_empty_comparison_does_not_invent_a_success_rate(self):
        self.assertEqual(aggregate([]),{})

    def test_incomplete_report_does_not_claim_complete_or_improved(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'report.txt';write_report(p,'failed','guard stopped',{},[])
            self.assertIn('COMPARISON: failed',p.read_text())
            self.assertIn('guard stopped',p.read_text())
