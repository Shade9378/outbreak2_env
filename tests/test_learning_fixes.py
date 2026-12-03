"""Learning gates for encoder isolation, time returns and reward invariants."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from src.environment.observations import ObservationEncoder
from src.environment.cleanrl_adapter import CleanRLActionEnv,CleanRLObservationEnv
from src.environment.learning_objective import LearningObjective
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module,Runtime


class DictionaryEnv(gym.Env):
    def __init__(self):
        self.description=ObservationEncoder().description()
        self.observation_space=spaces.Dict({k:spaces.Box(-np.inf,np.inf,tuple(v),np.float32) for k,v in self.description['shapes'].items()})
        self.action_space=spaces.Discrete(2);self.tick=0
        self.state={k:np.zeros(v,np.float32) for k,v in self.description['shapes'].items()}
        self.state['player_valid'][:]=1;self.state['map'][:]=1;self.state['map_valid'][:]=1
        self.state['room'][:]=[.04,.003,0];self.state['room_valid'][:]=1

    def reset(self,**kwargs):self.tick=0;return self.state,dict(game_counter=0)
    def step(self,action):self.tick+=4;return self.state,0.,False,False,dict(total_elapsed_updates=4,game_counter=self.tick,diagnostics={})


class LearningFixTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def verified_events(self):
        return dict(schema='outbreak.verified_objectives.v1',scenario=40,
            bits=[dict(index=i,meaning='synthetic goal '+str(i),verified=True,evidence='controlled test fixture') for i in range(10)])

    def test_static_map_stored_once_and_dynamic_history_retained(self):
        raw=DictionaryEnv();env=CleanRLObservationEnv(CleanRLActionEnv(raw),raw.description,encoder='map_state_v1')
        x,_=env.reset();layout=env.interface['layout'];self.assertEqual(layout['static_size'],3077)
        self.assertEqual(x.size,layout['dynamic_size']*4+3077)
        first=x.copy();raw.state['player'][0]=.5;y,_,_,_,_=env.step(0)
        np.testing.assert_array_equal(first[-3077:],y[-3077:]);self.assertFalse(np.array_equal(first[:-3077],y[:-3077]))

    def test_encoder_actor_and_critic_have_nonzero_state_gradients(self):
        raw=DictionaryEnv();env=CleanRLObservationEnv(CleanRLActionEnv(raw),raw.description,encoder='map_state_v1');x,_=env.reset()
        torch.manual_seed(1)
        agent=make_agent(upstream_module().Agent,SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space),env.interface)
        data=torch.tensor(x[None],requires_grad=True);loss=agent.actor(data)[0,0]+agent.get_value(data)[0,0];loss.backward()
        self.assertTrue(torch.isfinite(data.grad).all());self.assertGreater(float(data.grad.abs().sum()),0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in agent.actor[0].map_net.parameters()))

    def test_pose_ablation_ignores_other_dynamic_inputs_after_optimizer_step(self):
        from tools.cleanrl_input_masks import restrict_to_pose
        raw=DictionaryEnv();env=CleanRLObservationEnv(CleanRLActionEnv(raw),raw.description,encoder='map_state_v1');x,_=env.reset()
        agent=make_agent(upstream_module().Agent,SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space),env.interface)
        keep=restrict_to_pose(agent.actor[0],env.interface)
        data=torch.tensor(np.stack([x,x]));changed=data.clone()
        ignored=sorted(set(range(env.interface['layout']['dynamic_size']*4))-set(keep))
        changed[:,ignored]=torch.randn_like(changed[:,ignored])
        optimizer=torch.optim.Adam(agent.parameters(),lr=.001)
        for _ in range(2):
            torch.testing.assert_close(agent.actor(data),agent.actor(changed),rtol=0,atol=0)
            optimizer.zero_grad();agent.actor(changed).square().mean().backward();optimizer.step()
        torch.testing.assert_close(agent.actor(data),agent.actor(changed),rtol=0,atol=0)

    def test_pose_ablation_survives_ppo_resume(self):
        def factory():
            raw=DictionaryEnv()
            raw.synchronize=lambda:(raw.state,0.,False,False,dict(game_counter=raw.tick))
            return CleanRLObservationEnv(CleanRLActionEnv(raw),raw.description,encoder='map_state_v1')
        provenance=dict(method='d3rlpy DiscreteBC',dynamic_input_ablation='position, heading and their validity only')
        overrides=dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            Runtime(factory,root/'first',overrides,device='cpu',synthetic=True,run_config=dict(actor_warm_start=provenance)).run()
            Runtime(factory,root/'second',overrides,device='cpu',synthetic=True,resume=root/'first/last.pt').run()
            checkpoint=torch.load(root/'second/last.pt',weights_only=True)
            self.assertTrue(checkpoint['configuration']['input_ablation_gradient_mask'])
            self.assertEqual(checkpoint['configuration']['actor_warm_start'],provenance)
            self.assertEqual(int(checkpoint['agent']['actor.0.branches.branch_enemies.0.weight'].count_nonzero()),0)

    def test_visual_encoder_never_requires_telemetry(self):
        raw=DictionaryEnv();env=CleanRLObservationEnv(CleanRLActionEnv(raw),{},'visual',2,lambda:np.zeros((1,48,64),np.uint8),'map_state_v1')
        a=env.observation({'bad':np.nan},True);self.assertEqual(a.size,6144)
        agent=make_agent(upstream_module().Agent,SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space),env.interface)
        self.assertEqual(agent.actor(torch.tensor(a[None])).shape,(1,2));self.assertIsNone(env.interface['state_schema'])

    def test_hybrid_and_modern_heads_load_the_same_encoder_layout(self):
        for mode in ('state','hybrid'):
            raw=DictionaryEnv();raw.action_space=spaces.Box(-1,1,(10,),np.float32)
            env=CleanRLObservationEnv(CleanRLActionEnv(raw),raw.description,mode,2,
                lambda:np.zeros((1,48,64),np.uint8),'map_state_v1')
            x,_=env.reset();boundary=SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space)
            first=make_agent(upstream_module(True).Agent,boundary,env.interface)
            second=make_agent(upstream_module(True).Agent,boundary,env.interface);second.load_state_dict(first.state_dict())
            with torch.no_grad():
                a=first.actor_mean(torch.tensor(x[None]));b=second.actor_mean(torch.tensor(x[None]))
            torch.testing.assert_close(a,b);self.assertEqual(a.shape,(1,10));env.close()

    def test_task_wrapper_keeps_semantic_catalog_and_rejects_nan(self):
        from src.environment.semantic_actions import catalog
        raw=DictionaryEnv();raw.catalog=catalog()
        wrapped=LearningObjective(raw,dict(gamma=.99,potential_scale=0.))
        env=CleanRLObservationEnv(CleanRLActionEnv(wrapped),raw.description,encoder='map_state_v1')
        self.assertEqual(env.interface['action_catalog']['sha256'],raw.catalog['sha256'])
        with self.assertRaises(ValueError):LearningObjective(raw,dict(reference_updates=float('nan')))
        env.close()

    def test_incoherent_event_sample_does_not_invent_progress(self):
        raw=DictionaryEnv();events={'bits':0,'denominator':10,'scenario':40,'valid':True}
        raw.reset=lambda **kw:(raw.state,dict(diagnostics=dict(objective_events=dict(events))))
        raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=30,diagnostics=dict(objective_events=dict(events))))
        env=LearningObjective(raw,dict(gamma=1.,potential_scale=.25,event_potential=True,verified_objectives=self.verified_events()));env.reset()
        events.update(valid=False,bits=(1<<63));self.assertEqual(env.step(0)[1],0.)
        events.update(valid=True,bits=1);self.assertAlmostEqual(env.step(0)[1],.025)

    def test_duration_aware_gae_matches_equal_time_terminal_returns(self):
        runtime=Runtime.__new__(Runtime);runtime.args=SimpleNamespace(gae_lambda=1.)
        results=[]
        for durations in ([4]*10,[20]*2):
            runtime.transition_discounts=[.99**(d/30) for d in durations]
            runtime.transition_lambda_powers=[d/30 for d in durations]
            rewards=torch.zeros(len(durations),1);rewards[-1,0]=-runtime.transition_discounts[-1]
            values=torch.zeros_like(rewards);dones=torch.zeros_like(rewards)
            _,returns=runtime.advantages(rewards,values,dones,torch.zeros(1,1),torch.ones(1))
            results.append(float(returns[0,0]))
        self.assertAlmostEqual(results[0],results[1],places=6)
        self.assertAlmostEqual(results[0],-.99**(40/30),places=6)

    def test_terminal_discount_independent_of_action_segmentation(self):
        for durations in ([4]*10,[20]*2):
            discount=1.;total=0.
            for i,duration in enumerate(durations):
                step_discount=.99**(duration/30)
                reward=step_discount*(-1. if i==len(durations)-1 else 0.)
                total+=discount*reward;discount*=step_discount
            self.assertAlmostEqual(total,-.99**(40/30),places=12)

    def test_objective_potential_telescopes_and_cannot_farm_bit_reset(self):
        raw=DictionaryEnv();events={'bits':0,'denominator':10,'scenario':40,'valid':True}
        raw.reset=lambda **kw:(raw.state,dict(diagnostics=dict(objective_events=dict(events))))
        raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=30,diagnostics=dict(objective_events=dict(events))))
        env=LearningObjective(raw,dict(gamma=1.,potential_scale=.25,event_potential=True,verified_objectives=self.verified_events()));env.reset()
        events['bits']=1;r1=env.step(0)[1];events['bits']=0;r2=env.step(0)[1];events['bits']=1;r3=env.step(0)[1]
        self.assertAlmostEqual(r1,.025);self.assertEqual(r2,0);self.assertEqual(r3,0)

    def test_variable_duration_gae_cuts_off_terminal_bootstrap(self):
        bridge=Runtime.__new__(Runtime);bridge.args=SimpleNamespace(gae_lambda=.95)
        bridge.transition_discounts=[.9,.8];bridge.transition_lambda_powers=[1,2]
        advantages,returns=bridge.advantages(torch.tensor([[0.],[1.]]),torch.zeros(2,1),torch.zeros(2,1),torch.tensor([[100.]]),torch.ones(1))
        self.assertAlmostEqual(float(returns[1]),1.);self.assertAlmostEqual(float(returns[0]),.9*.95,places=6)

    def test_unknown_completion_meaning_cannot_enable_event_shaping(self):
        raw=DictionaryEnv()
        with self.assertRaises(ValueError):LearningObjective(raw,dict(event_potential=True))
        evidence=self.verified_events();evidence['bits'][0]['verified']=False
        with self.assertRaises(ValueError):LearningObjective(raw,dict(event_potential=True,verified_objectives=evidence))

    def test_door_arrival_accepts_its_actual_destination_without_game_clear(self):
        raw=DictionaryEnv();task=dict(kind='reach_location',room='0400300',success_room='0400100',position=[10000,10000],radius=180,horizon=512)
        env=LearningObjective(raw,dict(gamma=.999,task=task,potential_scale=.25));env.reset()
        raw.state['room'][:]=[.04,.001,0]
        _,_,term,_,info=env.step(0)
        self.assertTrue(term);self.assertTrue(info['task_success']);self.assertFalse(info.get('success',False));self.assertEqual(info['task_best_distance'],0)

    def test_matching_coordinates_in_an_unrelated_room_do_not_count(self):
        raw=DictionaryEnv();task=dict(kind='reach_location',room='0400300',success_room='0400100',position=[10000,10000],radius=180,horizon=512)
        env=LearningObjective(raw,dict(gamma=.999,task=task,potential_scale=.25));env.reset()
        raw.state['room'][:]=[.04,.002,0];raw.state['player'][0]=raw.state['player'][2]=1.
        _,_,term,_,info=env.step(0)
        self.assertFalse(term);self.assertFalse(info['task_success']);self.assertIsNone(info['task_distance'])

    def test_transient_missing_navigation_pose_withholds_progress(self):
        raw=DictionaryEnv();task=dict(kind='reach_location',room='0400300',position=[10000,10000],radius=180,horizon=512)
        env=LearningObjective(raw,dict(gamma=.999,task=task,potential_scale=.25));env.reset()
        raw.state['player_valid'][0]=0
        _,reward,term,_,info=env.step(0)
        self.assertTrue(math.isfinite(reward));self.assertFalse(term);self.assertFalse(info['task_success']);self.assertIsNone(info['task_distance'])
        with self.assertRaises(RuntimeError):env.reset()

    def test_recognized_but_unapproved_completion_bit_has_zero_reward(self):
        raw=DictionaryEnv();events={'bits':0,'denominator':51,'scenario':40,'valid':True}
        raw.reset=lambda **kw:(raw.state,dict(diagnostics=dict(objective_events=dict(events))))
        raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=30,diagnostics=dict(objective_events=dict(events))))
        env=LearningObjective(raw,dict(gamma=1.,potential_scale=.25,event_potential=True,verified_objectives=self.verified_events()));env.reset()
        events['bits']=1<<27;self.assertEqual(env.step(0)[1],0.)
        events['bits']|=1;self.assertAlmostEqual(env.step(0)[1],.025)


if __name__=='__main__':unittest.main()
