"""Reward direction, terminal cancellation and duration-credit regressions."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from src.environment.learning_objective import LearningObjective
from tests.test_learning_fixes import DictionaryEnv
from tools.cleanrl_runtime import Runtime
from tools.compare_turning_ppo import learning_settings


class NavigationRewardV2Tests(unittest.TestCase):
    def test_preset_preserves_task_and_matches_discount(self):
        objective,ppo=learning_settings(Path('data/tasks/restaurant_door_reward_v2.json'))
        self.assertEqual(objective['task'],json.loads(Path('data/tasks/restaurant_door.json').read_text()))
        self.assertEqual(objective['gamma'],ppo['gamma'])
        self.assertEqual(objective['reward_scale'],100)
        raw=DictionaryEnv();LearningObjective(raw,objective)
        old,old_ppo=learning_settings()
        self.assertEqual(old['navigation_reward'],'distance_cost_v1')
        self.assertEqual(old_ppo,dict(gamma=.95,gae_lambda=.97))

    def test_preset_rejects_changed_task_or_mismatched_credit(self):
        data=json.loads(Path('data/tasks/restaurant_door_reward_v2.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'preset.json'
            data['ppo']['gamma']=.99;path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'gamma/trace'):learning_settings(path)
            data['ppo']['gamma']=.995;data['learning_objective']['task']['radius']=200
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'exact restaurant'):learning_settings(path)

    def objective(self,mode='distance_cost_potential_v2',gamma=.995,scale=100.,horizon=512):
        raw=DictionaryEnv()
        config=dict(gamma=gamma,potential_scale=.5,reward_scale=scale,navigation_reward=mode,
            task=dict(kind='reach_location',room='0400300',position=[4000.,0.],radius=180,
                      horizon=horizon,distance_scale=4000.))
        env=LearningObjective(raw,config);env.reset()
        return raw,env

    def step(self,raw,env,x,units=12,term=False,trunc=False):
        raw.state['player'][0]=x/10000
        raw.step=lambda action:(raw.state,0.,term,trunc,dict(total_elapsed_updates=units))
        return env.step(0)

    def test_progress_positive_wait_and_retreat_negative(self):
        rewards=[]
        for x in (0,100,-100):
            raw,env=self.objective();rewards.append(self.step(raw,env,x)[1])
        self.assertLess(rewards[0],0)
        self.assertGreater(rewards[1],0)
        self.assertLess(rewards[2],rewards[0])

    def test_heading_only_does_not_earn_progress(self):
        raw,env=self.objective();raw.state['player'][5]=.5
        self.assertLess(self.step(raw,env,0)[1],0)

    def test_no_discounted_income_from_closed_position_loop(self):
        raw,env=self.objective();start=env.previous;weight=1.;total=cost=0.
        for x in (100,0,100,0):
            _,reward,_,_,info=self.step(raw,env,x)
            total+=weight*reward
            cost+=weight*100*info['reward_terms']['navigation_cost']
            weight*=info['transition_discount']
        self.assertAlmostEqual(total,cost+100*(weight*env.previous-start),places=10)
        self.assertLess(total,0)

    def test_goal_and_failure_remove_terminal_potential(self):
        for goal in (True,False):
            raw,env=self.objective();previous=env.previous
            _,reward,term,_,info=self.step(raw,env,4000 if goal else 100,term=not goal)
            self.assertTrue(term)
            self.assertEqual(info['task_success'],goal)
            self.assertAlmostEqual(info['reward_terms']['potential_shaping'],-previous)
            self.assertEqual(reward>0,goal)

    def test_truncation_retains_continuing_potential(self):
        raw,env=self.objective(horizon=1);previous=env.previous
        _,reward,term,trunc,info=self.step(raw,env,100)
        self.assertFalse(term);self.assertTrue(trunc)
        bootstrap=-100*env.previous
        self.assertAlmostEqual(reward+info['transition_discount']*bootstrap,
            100*(info['reward_terms']['navigation_cost']-previous),places=10)

    def test_positive_scale_multiplies_full_reward(self):
        outputs=[]
        for scale in (1.,100.):
            raw,env=self.objective(scale=scale);outputs.append(self.step(raw,env,100)[1])
        self.assertAlmostEqual(outputs[1],100*outputs[0])

    def test_stationary_cost_not_changed_by_action_segmentation(self):
        totals=[]
        for durations in ([4]*30,[30]*4,[120]):
            raw,env=self.objective();total=0.;weight=1.
            for duration in durations:
                _,reward,_,_,info=self.step(raw,env,0,duration)
                total+=weight*reward;weight*=info['transition_discount']
            totals.append(total)
        np.testing.assert_allclose(totals,totals[0],atol=1e-10)

    def test_progress_not_clipped_beyond_4000(self):
        raw,env=self.objective();raw.state['player'][0]=-1.;env.reset()
        previous=env.previous
        self.step(raw,env,-9900)
        self.assertGreater(env.previous,previous)

    def test_short_action_bias_under_constant_optimistic_critic(self):
        scores=[]
        for mode,gamma in (('distance_cost_v1',.95),('distance_cost_potential_v2',.995)):
            row=[]
            for x,units in ((0,4),(100,12)):
                raw,env=self.objective(mode,gamma,scale=1. if mode=='distance_cost_v1' else 100.)
                _,reward,_,_,info=self.step(raw,env,x,units)
                row.append(reward+info['transition_discount']*.2-.2)
            scores.append(row)
        self.assertGreater(scores[0][0],scores[0][1])
        self.assertGreater(scores[1][1],scores[1][0])

    def test_time_gae_uses_seconds_and_resets_without_credit_leak(self):
        runtime=Runtime.__new__(Runtime);runtime.args=SimpleNamespace(gae_lambda=1.)
        runtime.transition_discounts=[.9,.8,.7]
        runtime.transition_lambda_powers=[.1,.2,.3]
        a,_=runtime.advantages(torch.tensor([[0.],[1.],[100.]]),torch.zeros(3,1),
            torch.tensor([[0.],[0.],[1.]]),torch.zeros(1,1),torch.ones(1))
        np.testing.assert_allclose(a.numpy().ravel(),[.9,1.,100.],atol=1e-6)


if __name__=='__main__':unittest.main()
