"""Prefix actions/rewards are excluded and the learned prefix stays frozen."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch import nn
from gymnasium import spaces
from tools.frozen_pickup_prefix import FrozenPickupPrefix,policy_digest
from tools.cleanrl_runtime import Runtime


class FixedPolicy(nn.Module):
    def __init__(self):super().__init__();self.logits=nn.Parameter(torch.tensor([-100.,-100.,-100.,-100.,100.]))
    def actor(self,obs):return self.logits[None].expand(len(obs),-1)


class PrefixEnv:
    observation_space=spaces.Box(-np.inf,np.inf,(90,),np.float32)
    action_space=spaces.Discrete(7)
    def __init__(self,never_acquire=False):
        self.interface=dict(encoder='legacy',action_count=7,action_catalog=dict(actions=[dict(name=str(i)) for i in range(7)]),
            learning_objective=dict(task=dict(success_mode='restaurant_exit')))
        self.steps=0;self.phase=0;self.ready=False;self.resets=0;self.closed=False;self.previous=.37;self.never_acquire=never_acquire
    def result(self):
        milestones=['restaurant_entry','notebook_acquired','notebook_read_exit'] if self.phase>=2 else ['restaurant_entry','notebook_acquired'] if self.phase==1 else []
        if self.ready and self.steps>=2:milestones=milestones+['returned_outside']
        info=dict(total_elapsed_updates=4,game_counter=self.steps,transition_discount=.99,elapsed_reference_units=1.,
            task_success=self.ready and self.steps>=2,reward_terms=dict(base=0),notebook_task=dict(milestones=milestones),
            diagnostics=dict(player_health=2000,room=3 if self.phase==0 or self.ready and self.steps>=2 else 1,control_blocked=False,
                ui=dict(valid=True,active=self.phase==1),notebook_gate=dict(valid=True,notebook_owned=self.phase>=1,joseph_event=self.phase>=1,document_visible=self.phase==1)))
        return np.full(90,self.phase,np.float32),info
    def reset(self,**kwargs):
        self.steps=0;self.phase=0;self.ready=False;self.resets+=1;return self.result()
    def step(self,action):
        self.steps+=1
        if self.ready:
            obs,info=self.result();return obs,2.,self.steps>=2,False,info
        if not self.never_acquire:
            if action==4:self.phase=1
            if action==5 and self.phase==1:self.phase=2
        obs,info=self.result();return obs,1000.,False,False,info
    def begin_exit_learning(self,info):
        if self.phase!=2:raise RuntimeError('No real pickup/read')
        self.steps=0;self.ready=True;return dict(info,exit_learning_handoff=dict(steps_rebased=0,potential_preserved=self.previous))
    def get_wrapper_attr(self,name):return getattr(self,name)
    def close(self):self.closed=True


def wrapper(env,path):
    source=dict(action_catalog=dict(actions=env.interface['action_catalog']['actions'][:5]))
    return FrozenPickupPrefix(env,FixedPolicy(),source,'test-source',path,seed=123,max_steps=2,max_attempts=2)


class FrozenPrefixTests(unittest.TestCase):
    def test_handoff_private_rng_and_frozen_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw=PrefixEnv();env=wrapper(raw,Path(tmp)/'prefix.jsonl');initial=policy_digest(env.policy);rng=torch.get_rng_state().clone()
            try:
                obs,info=env.reset();self.assertEqual(raw.steps,0);self.assertEqual(raw.phase,2)
                self.assertEqual(info['frozen_prefix']['rewards_excluded'],2000.)
                self.assertEqual(info['frozen_prefix']['semantic_decisions'],2)
                self.assertEqual(info['exit_learning_handoff']['potential_preserved'],.37)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual(env.step(0)[1],2.);self.assertEqual(raw.steps,1)
                env.reset();self.assertEqual(raw.resets,2)
                self.assertEqual(policy_digest(env.policy),initial)
                self.assertTrue(all(not p.requires_grad and p.grad is None for p in env.policy.parameters()))
            finally:env.close()
            rows=[json.loads(line) for line in (Path(tmp)/'prefix.jsonl').read_text().splitlines()]
            self.assertTrue(all(not row['eligible_for_ppo'] for row in rows));self.assertTrue(raw.closed)
    def test_pickup_confirmation_precedes_read_handler(self):
        class ConfirmationEnv(PrefixEnv):
            def __init__(self):super().__init__();self.confirmed=False;self.actions=[]
            def result(self):
                obs,info=super().result()
                if self.phase==1 and not self.confirmed:
                    info['diagnostics']['ui']['active']=True;info['diagnostics']['notebook_gate']['document_visible']=False
                return obs,info
            def step(self,action):
                self.actions.append(int(action))
                if self.phase==1 and not self.confirmed:
                    if action==4:self.confirmed=True
                    self.steps+=1;obs,info=self.result();return obs,1000.,False,False,info
                return super().step(action)
        with tempfile.TemporaryDirectory() as tmp:
            raw=ConfirmationEnv();env=wrapper(raw,Path(tmp)/'prefix.jsonl')
            try:
                env.reset();self.assertEqual(raw.actions,[4,4,5]);self.assertEqual(raw.steps,0)
                self.assertTrue(env.ready);self.assertEqual(env.last_summary['semantic_decisions'],3)
            finally:env.close()

    def test_world_viewer_activation_after_ownership_is_excluded(self):
        class ActivationEnv(PrefixEnv):
            def __init__(self):super().__init__();self.activations=0;self.turned=False;self.actions=[]
            def result(self):
                obs,info=super().result()
                if self.phase==1 and self.activations<2:
                    info['diagnostics']['ui']['active']=False
                    info['diagnostics']['notebook_gate']['document_visible']=False
                return obs,info
            def step(self,action):
                self.actions.append(int(action))
                if self.phase==1 and self.activations<2:
                    if action==2:self.turned=True
                    if action==4 and self.turned:self.activations+=1;self.turned=False
                    self.steps+=1;obs,info=self.result();return obs,1000.,False,False,info
                return super().step(action)
        with tempfile.TemporaryDirectory() as tmp:
            raw=ActivationEnv();env=wrapper(raw,Path(tmp)/'prefix.jsonl')
            try:
                _,info=env.reset();self.assertEqual(raw.actions,[4,2,4,2,4,5])
                self.assertEqual(info['frozen_prefix']['semantic_decisions'],6)
                self.assertEqual(info['frozen_prefix']['rewards_excluded'],6000.)
                self.assertEqual(raw.steps,0);self.assertTrue(env.ready)
            finally:env.close()

    def test_failed_prefix_has_no_learning_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw=PrefixEnv(never_acquire=True);env=wrapper(raw,Path(tmp)/'prefix.jsonl')
            try:
                with self.assertRaisesRegex(RuntimeError,'exhausted reset attempts'):env.reset()
                self.assertEqual(raw.resets,2);self.assertFalse(env.ready)
                with self.assertRaisesRegex(RuntimeError,'reset is required'):env.step(0)
            finally:env.close()
    def test_actual_cleanrl_collects_only_exit_transitions_and_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);envs=[]
            def factory(index):
                def create():
                    env=wrapper(PrefixEnv(),root/f'prefix_{index}.jsonl');envs.append(env);return env
                return create
            factories=[factory(0),factory(1)]
            runtime=Runtime(factories[0],root/'run',dict(total_timesteps=8,num_steps=2,num_minibatches=1,update_epochs=1),
                synthetic=True,device='cpu',env_factories=factories)
            result=runtime.run();self.assertEqual(result['steps_this_run'],8)
            self.assertEqual(result['updates_this_run'],2);self.assertEqual(len(result['episodes']),4)
            self.assertTrue(all(e['steps']==2 and e['return_']==4. for e in result['episodes']))
            self.assertTrue(all(e['frozen_prefix']['prefix_excluded_from_ppo'] for e in result['episodes']))
            steps=[json.loads(line) for line in (root/'run/steps.jsonl').read_text().splitlines()]
            self.assertEqual(sum(row['kind']=='policy_step' for row in steps),8)
            self.assertTrue(all(env.closed for env in envs))
            self.assertTrue(all(p.grad is None for env in envs for p in env.policy.parameters()))


if __name__=='__main__':unittest.main()
