import copy
import unittest
from tools.staged_notebook_curriculum import mastery,choose_screen
from tools.evaluate_curriculum_policy import compatible


class StagedCurriculumTests(unittest.TestCase):
    def test_zoo_action_expansion_preserves_pickup_head_and_adds_small_logits(self):
        import torch
        import gymnasium as gym
        from types import SimpleNamespace
        from tools.cleanrl_runtime import upstream_module
        from tools.train_curriculum_chunk import transfer
        cls=upstream_module().Agent
        spaces=SimpleNamespace(single_observation_space=gym.spaces.Box(-1,1,(88,)),single_action_space=gym.spaces.Discrete(5))
        original=cls(spaces)
        actions=[dict(name=str(i),phases=[]) for i in range(7)]
        previous=dict(action_count=5,action_catalog=dict(actions=actions[:5]),notebook_pickup_actions='navigation_interact_only_v1')
        saved=dict(interface=previous,agent=original.state_dict(),optimizer=torch.optim.Adam(original.parameters()).state_dict(),
            configuration=dict(environment=dict(learning_objective=dict(task=dict(success_mode='notebook_pickup')))))
        current=dict(action_count=7,action_catalog=dict(actions=actions))
        spaces.single_action_space=gym.spaces.Discrete(7)
        result=transfer(saved,dict(learning_objective=dict(task=dict(success_mode='zoo_entry'))),current,spaces,'hash')
        expanded=cls(spaces);expanded.load_state_dict(result['agent'])
        observations=torch.randn(16,88)
        self.assertTrue(torch.allclose(original.actor(observations),expanded.actor(observations)[:,:5],atol=1e-6))
        self.assertTrue(torch.equal(expanded.actor(observations)[:,5:],torch.full((16,2),-2.)))
        self.assertEqual(result['optimizer']['state'],{})

    def test_zoo_action_expansion_keeps_all_ninety_learned_inputs(self):
        import torch
        import gymnasium as gym
        from types import SimpleNamespace
        from tools.cleanrl_runtime import upstream_module
        from tools.train_curriculum_chunk import transfer
        cls=upstream_module().Agent
        spaces=SimpleNamespace(single_observation_space=gym.spaces.Box(-1,1,(90,)),single_action_space=gym.spaces.Discrete(5))
        original=cls(spaces);actions=[dict(name=str(i),phases=[]) for i in range(7)]
        old=dict(action_count=5,action_catalog=dict(actions=actions[:5]),notebook_pickup_actions='navigation_interact_only_v1',notebook_bearing=dict(version='target_bearing_v1'))
        saved=dict(interface=old,agent=original.state_dict(),optimizer=torch.optim.Adam(original.parameters()).state_dict(),
            configuration=dict(environment=dict(learning_objective=dict(task=dict(success_mode='notebook_pickup')))))
        current=dict(old,action_count=7,action_catalog=dict(actions=actions));current.pop('notebook_pickup_actions')
        spaces.single_action_space=gym.spaces.Discrete(7)
        for goal in ('restaurant_exit','zoo_entry'):
            result=transfer(saved,dict(notebook_target_bearing=True,learning_objective=dict(task=dict(success_mode=goal))),current,spaces,'hash')
            expanded=cls(spaces);expanded.load_state_dict(result['agent']);observations=torch.randn(16,90)
            torch.testing.assert_close(original.actor(observations),expanded.actor(observations)[:,:5])
            torch.testing.assert_close(original.critic(observations),expanded.critic(observations))
            self.assertEqual(result['agent']['actor.0.weight'].shape,(64,90))
            self.assertEqual(result['optimizer']['state'],{})

    def test_pickup_context_expansion_preserves_original_five_logits(self):
        import torch
        import gymnasium as gym
        from types import SimpleNamespace
        from tools.cleanrl_runtime import upstream_module
        from tools.train_curriculum_chunk import transfer
        cls=upstream_module().Agent
        spaces=SimpleNamespace(single_observation_space=gym.spaces.Box(-1,1,(72,)),single_action_space=gym.spaces.Discrete(5))
        original=cls(spaces)
        actions=[dict(name=str(i),phases=[]) for i in range(5)]
        previous=dict(action_count=5,action_catalog=dict(actions=actions))
        saved=dict(interface=previous,agent=original.state_dict(),optimizer=torch.optim.Adam(original.parameters()).state_dict(),
            configuration=dict(environment=dict(learning_objective=dict(task=dict(success_mode='room_entry')))))
        current=dict(action_count=5,action_catalog=dict(actions=actions),notebook_context={'features':16})
        spaces.single_observation_space=gym.spaces.Box(-1,1,(88,))
        result=transfer(saved,dict(learning_objective=dict(task=dict(success_mode='notebook_pickup'))),current,spaces,'hash')
        expanded=cls(spaces);expanded.load_state_dict(result['agent'])
        observations=torch.randn(16,72);context=torch.randn(16,16)
        self.assertTrue(torch.allclose(original.actor(observations),expanded.actor(torch.cat((observations,context),1)),atol=1e-6))
        self.assertEqual(result['optimizer']['state'],{})
        saved['interface']['interaction_clock']='private_process_boundary_v1';current['interaction_clock']='native_poll_gate_v1'
        config=dict(learning_objective=dict(task=dict(success_mode='notebook_pickup')))
        with self.assertRaisesRegex(ValueError,'Shared curriculum'):transfer(saved,config,current,spaces,'hash')
        config['input_boundary']='native_poll_gate_v1'
        native=transfer(saved,config,current,spaces,'hash')
        self.assertEqual(native['configuration']['staged_transfer']['clock_migration'],
            dict(previous='private_process_boundary_v1',current='native_poll_gate_v1'))
        self.assertTrue(torch.equal(native['agent']['actor.0.weight'][:,:72],saved['agent']['actor.0.weight']))

    def test_stage_transfer_cannot_skip_pickup_or_change_observations(self):
        import torch
        from tools.train_curriculum_chunk import transfer
        previous=dict(action_count=7,features=88,action_catalog=dict(actions=[{'name':'forward'}]),learning_objective={'task':{'success_mode':'notebook_pickup'}})
        saved=dict(interface=previous,agent={'actor.0.weight':torch.ones(64,88)},optimizer=dict(state={1:dict(step=torch.tensor(1))}),
            configuration=dict(environment=dict(learning_objective=previous['learning_objective'])))
        current=copy.deepcopy(previous);current['learning_objective']={'task':{'success_mode':'zoo_entry'}}
        config=dict(learning_objective=current['learning_objective'])
        result=transfer(saved,config,current,None,'hash')
        self.assertTrue(torch.equal(result['agent']['actor.0.weight'],saved['agent']['actor.0.weight']))
        self.assertEqual(result['optimizer']['state'],{})
        invalid=copy.deepcopy(current);invalid['features']=89
        with self.assertRaises(ValueError):transfer(saved,config,invalid,None,'hash')
        saved['configuration']['environment']['learning_objective']['task']['success_mode']='gate_interaction'
        with self.assertRaisesRegex(ValueError,'stage transition'):transfer(saved,config,current,None,'hash')

    def case(self,first=9,second=9):
        return dict(checkpoint_unchanged=True,episodes=[dict(success=i<count,minimum_health=2000)
            for count in (first,second) for i in range(10)])

    def test_exit_to_gate_keeps_shared_head_and_resets_only_optimizer_state(self):
        import torch
        from tools.train_curriculum_chunk import transfer
        previous=dict(action_count=7,features=90,action_catalog=dict(actions=[{'name':'forward'}]),learning_objective={'task':{'success_mode':'restaurant_exit'}})
        saved=dict(interface=previous,agent={'actor.0.weight':torch.ones(64,90)},optimizer=dict(state={1:dict(step=torch.tensor(1))}),
            configuration=dict(environment=dict(learning_objective=previous['learning_objective'])))
        current=copy.deepcopy(previous);current['learning_objective']={'task':{'success_mode':'zoo_entry'}}
        result=transfer(saved,dict(learning_objective=current['learning_objective']),current,None,'hash')
        self.assertTrue(torch.equal(result['agent']['actor.0.weight'],saved['agent']['actor.0.weight']))
        self.assertEqual(result['optimizer']['state'],{})

    def test_two_separate_reliability_windows_required(self):
        self.assertTrue(mastery(self.case()))
        self.assertFalse(mastery(self.case(8,10)))
        self.assertFalse(mastery(self.case(10,8)))
        incomplete=self.case();incomplete['episodes'].pop();self.assertFalse(mastery(incomplete))

    def test_damage_or_changed_checkpoint_cannot_promote(self):
        changed=self.case();changed['checkpoint_unchanged']=False;self.assertFalse(mastery(changed))
        damaged=self.case();damaged['episodes'][0]['minimum_health']=1999;self.assertFalse(mastery(damaged))

    def test_screen_selects_success_rate_then_speed_not_latest_filename(self):
        slow=dict(checkpoint='last.pt',checkpoint_unchanged=True,successes=2,episodes=[dict(success=True,decisions=400),dict(success=True,decisions=450),dict(success=False,decisions=512)])
        fast=copy.deepcopy(slow);fast['checkpoint']='earlier.pt'
        fast['episodes'][0]['decisions']=100;fast['episodes'][1]['decisions']=120
        self.assertIs(choose_screen(dict(status='complete',training=False,cases=[slow,fast])),fast)

    def test_frozen_check_cannot_relabel_different_goal_or_buttons(self):
        original=dict(features=72,learning_objective={'goal':'entry'},action_execution='old',action_catalog={'actions':[{'name':'forward'}]})
        current=copy.deepcopy(original);current['action_execution']='new';compatible(original,current)
        current['learning_objective']['goal']='pickup'
        with self.assertRaises(ValueError):compatible(original,current)
