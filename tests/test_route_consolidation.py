import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
from tools.distill_route_policy import kl_rows,validate_data
from tools.route_consolidation import collect,evaluate
from tests.test_frozen_pickup_prefix import PrefixEnv,wrapper


class TeacherEnv:
    interface=dict(action_catalog=dict(actions=[dict(name=str(i)) for i in range(7)]))
    def __init__(self):self.observer=None;self.steps=0;self.checks=0
    def info(self):
        return dict(task_success=self.steps==1,learning_scope='unified_save3_to_restaurant_exit',
            diagnostics=dict(player_health=2000),notebook_task=dict(milestones=['restaurant_entry','notebook_acquired','notebook_read_exit','returned_outside']))
    def reset(self):
        self.steps=0
        if self.observer:
            for phase in ('pickup','ui'):self.observer(np.zeros(90,np.float32),np.eye(7,dtype=np.float32)[4],phase)
        return np.zeros(90,np.float32),self.info()
    def step(self,action):self.steps+=1;return np.ones(90,np.float32),1.,True,False,self.info()
    def frozen(self):self.checks+=1


class ConsolidationTests(unittest.TestCase):
    def test_evaluation_obeys_the_declared_stage_horizon(self):
        class TwoSteps(TeacherEnv):
            def step(self,action):
                obs,reward,_,trunc,info=super().step(action)
                info['task_success']=self.steps==2
                return obs,reward,self.steps==2,trunc,info
        policy=nn.Module();policy.actor=nn.Linear(90,7);policy.requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'horizon'):
                evaluate([TwoSteps()],policy,1,Path(tmp),lambda:None,horizon=1)
            result=evaluate([TwoSteps()],policy,1,Path(tmp),lambda:None,horizon=2)
            self.assertEqual(result['successes'],1);self.assertEqual(result['episodes'][0]['steps'],2)

    def test_kl_matches_distribution_and_has_actor_gradient(self):
        logits=torch.tensor([[2.,0.,-1.]],requires_grad=True);target=torch.softmax(logits.detach(),-1)
        torch.testing.assert_close(kl_rows(logits,target),torch.zeros(1),atol=1e-6,rtol=0)
        loss=kl_rows(logits,torch.tensor([[0.,0.,1.]])).mean();loss.backward()
        self.assertLess(float(logits.grad[0,2]),0);self.assertTrue(torch.isfinite(logits.grad).all())

    def test_prefix_observer_records_before_action_and_explicit_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            env=wrapper(PrefixEnv(),Path(tmp)/'prefix.jsonl');records=[];env.observer=lambda *row:records.append(row)
            try:
                env.reset();self.assertEqual([r[2] for r in records],['pickup','ui'])
                self.assertTrue(np.all(records[0][0]==0));self.assertTrue(np.all(records[1][0]==1))
                self.assertEqual(int(records[0][1].argmax()),4);self.assertEqual(int(records[1][1].argmax()),5)
                self.assertTrue(all(r[1].shape==(7,) and abs(float(r[1].sum())-1)<1e-6 for r in records))
            finally:env.close()

    def test_collection_groups_complete_routes_and_evaluation_keeps_one_actor(self):
        policy=nn.Module();policy.actor=nn.Linear(90,7);policy.requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            envs=[TeacherEnv() for _ in range(4)];root=Path(tmp)
            result=collect(envs,policy,envs[0].interface,2,root,lambda:None)
            self.assertEqual(result['rows'],24);self.assertEqual(len(result['routes']),8)
            with np.load(root/'teacher_dataset.npz') as archive:data={key:archive[key] for key in archive.files}
            train,valid=validate_data(data)
            self.assertEqual(set(data['route_ids'][train])&set(data['route_ids'][valid]),set())
            self.assertEqual(sum(valid),6)
            evaluated=evaluate([TeacherEnv(),TeacherEnv()],policy,4,root,lambda:None)
            self.assertEqual(evaluated['successes'],4);self.assertTrue(evaluated['one_actor']);self.assertFalse(evaluated['policy_switching'])

    def test_invalid_teacher_probabilities_and_missing_heldout_phase_rejected(self):
        data=dict(observations=np.zeros((6,90),np.float32),targets=np.full((6,7),1/7,np.float32),
            phases=np.array([0,1,2,0,1,2]),route_ids=np.array([0,0,0,3,3,3]))
        validate_data(data);data['targets'][0]=0
        with self.assertRaisesRegex(ValueError,'distributions'):validate_data(data)
        data['targets'][0]=1/7;data['phases'][-1]=1
        with self.assertRaisesRegex(ValueError,'Every phase'):validate_data(data)


if __name__=='__main__':unittest.main()
