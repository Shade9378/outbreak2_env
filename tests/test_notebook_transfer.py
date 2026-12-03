"""Expanded prompt/context tensors retain learned navigation outputs exactly."""
import unittest
from types import SimpleNamespace
import gymnasium as gym
import torch
from tools.cleanrl_runtime import upstream_module
from tools.train_notebook_gate import migrate,continue_stage
import copy


class NotebookTransferTests(unittest.TestCase):
    def test_timing_continuation_keeps_learned_state_and_rejects_layout_changes(self):
        interface=dict(action_count=7,notebook_context=True,features=88,action_execution='old',
            action_catalog=dict(actions=[dict(name='wait',phases=[])],execution='old'))
        config=dict(learning_objective=dict(task=dict(kind='notebook_gate')))
        saved=dict(interface=interface,agent={'actor.0.weight':torch.ones(64,88)},
            optimizer=dict(state={1:dict(step=torch.tensor(3))}),configuration=dict(environment=config),global_step=99,updates=7)
        current=copy.deepcopy(interface);current['action_execution']='local_consumer_ui_ticks_v2'
        current['action_catalog']['execution']='new'
        result=continue_stage(saved,config,current,'hash')
        self.assertTrue(torch.equal(saved['agent']['actor.0.weight'],result['agent']['actor.0.weight']))
        self.assertEqual(result['optimizer'],saved['optimizer']);self.assertEqual(result['global_step'],99)
        invalid=copy.deepcopy(current);invalid['features']=89
        with self.assertRaisesRegex(ValueError,'layout'):continue_stage(saved,config,invalid,'hash')
        invalid=copy.deepcopy(current);invalid['action_catalog']['actions'][0]['name']='shoot'
        with self.assertRaisesRegex(ValueError,'recipes'):continue_stage(saved,config,invalid,'hash')

    def test_shared_tensors_preserved_new_context_zero_and_optimizer_reset(self):
        cls=upstream_module().Agent
        spaces=SimpleNamespace(single_observation_space=gym.spaces.Box(-1,1,(72,)),single_action_space=gym.spaces.Discrete(5))
        actor=cls(spaces);optimizer=torch.optim.Adam(actor.parameters(),lr=.0003)
        saved=dict(interface=dict(action_count=5,navigation_feedback=True),agent=actor.state_dict(),
            optimizer=optimizer.state_dict(),configuration=dict(environment=dict(learning_objective=dict(task=dict(success_mode='room_entry')))),global_step=34512,updates=269)
        spaces.single_observation_space=gym.spaces.Box(-1,1,(88,));spaces.single_action_space=gym.spaces.Discrete(7)
        result=migrate(saved,{},dict(action_count=7,notebook_context=True),spaces,'testhash')
        self.assertTrue(torch.equal(result['agent']['actor.0.weight'][:,:72],saved['agent']['actor.0.weight']))
        self.assertEqual(torch.count_nonzero(result['agent']['actor.0.weight'][:,72:]),0)
        self.assertTrue(torch.equal(result['agent']['actor.4.weight'][:5],saved['agent']['actor.4.weight']))
        self.assertEqual(result['optimizer']['state'],{})
        self.assertEqual((result['global_step'],result['updates']),(34512,269))


if __name__=='__main__':unittest.main()
