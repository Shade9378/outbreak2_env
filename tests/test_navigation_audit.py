"""Targeted reward, input-clock and advantage audit regressions."""
import math
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import torch
from src.environment.outbreak_env import OutbreakEnv
from src.environment.learning_objective import LearningObjective
from tests.test_learning_fixes import DictionaryEnv
from tests.test_outbreak_env import FakeBackend
from tools.cleanrl_runtime import Runtime
from src.environment.reset_protocol import load_verified,saved_ui_clock


class NavigationAuditTests(unittest.TestCase):
    def test_saved_clock_is_read_from_known_ee_member_without_extracting(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture.p2s'
            with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive,archive.open('eeMemory.bin','w') as stream:
                for offset in range(0,0x2000000,65536):
                    chunk=bytearray(65536)
                    if offset<=0x300974<offset+65536:struct.pack_into('<I',chunk,0x300974-offset,24355)
                    stream.write(chunk)
            stat=path.stat();self.assertEqual(saved_ui_clock(str(path),stat.st_size,stat.st_mtime_ns),24355)

    def test_queued_load_requires_clock_rollback_and_progress_not_only_matching_anchors(self):
        class Client:
            def __init__(self,clocks):self.clocks=iter(clocks);self.anchor_reads=0;self.loads=[]
            def read(self,fields):
                if fields[0].name=='_reset_ui_tick':return {'_reset_ui_tick':next(self.clocks)}
                self.anchor_reads+=1;return {'health':2000}
            def load_slot(self,slot):self.loads.append(slot)
        from src.environment.pcsx2_backend import Field
        reset=dict(state_file=__file__,slot=3,expected={'health':{'value':2000}},timeout_seconds=10)
        for clocks,before in [([24445,24446,24447,24355,24357,24359,24360],24445),([24355,24360,24372,24355,24359,24360],24372),([1000,24355,24359,24360],1000)]:
            client=Client(clocks)
            with patch('src.environment.reset_protocol.saved_ui_clock',return_value=24355),patch('src.environment.reset_protocol.time.sleep'):
                values,proof=load_verified(client,reset,[Field('health',0,'u16')])
            self.assertEqual(client.loads,[3]);self.assertEqual(client.anchor_reads,1);self.assertEqual(proof['before_ui_tick'],before)
            self.assertGreaterEqual(proof['ready_ui_tick']-proof['restored_ui_tick'],4)

    def test_queued_load_without_discontinuity_is_rejected(self):
        client=SimpleNamespace(read=lambda fields:{'_reset_ui_tick':24445},load_slot=lambda slot:None)
        reset=dict(state_file=__file__,slot=3,expected={'health':{'value':2000}},timeout_seconds=10)
        with patch('src.environment.reset_protocol.saved_ui_clock',return_value=24355),patch('src.environment.reset_protocol.time.sleep'),patch('src.environment.reset_protocol.time.monotonic',side_effect=[0,0,11]):
            with self.assertRaisesRegex(RuntimeError,'not confirmed'):load_verified(client,reset,[])

    def test_second_reload_during_anchor_capture_is_rejected(self):
        from src.environment.pcsx2_backend import Field
        clocks=iter([24445,24355,24359,24357])
        client=SimpleNamespace(read=lambda fields:({'_reset_ui_tick':next(clocks)} if fields[0].name=='_reset_ui_tick' else {'health':2000}),load_slot=lambda slot:None)
        reset=dict(state_file=__file__,slot=3,expected={'health':{'value':2000}},timeout_seconds=10)
        with patch('src.environment.reset_protocol.saved_ui_clock',return_value=24355),patch('src.environment.reset_protocol.time.sleep'):
            with self.assertRaisesRegex(RuntimeError,'after reset anchor capture'):load_verified(client,reset,[Field('health',0,'u16')])

    def test_launcher_requires_explicit_reward_before_starting_private_emulator(self):
        from tools.train_session import main
        with patch.object(sys,'argv',['train_session','--output','unused','--navigation-task','data/tasks/restaurant_door.json']),patch('tools.train_session.Path.read_text',return_value='{}'),patch('tools.train_session.start_instance') as start:
            with self.assertRaises(SystemExit) as result:main()
            self.assertEqual(result.exception.code,2);start.assert_not_called()

    def test_changed_dense_objective_rejects_old_checkpoint_before_environment(self):
        old=dict(format='outbreak.cleanrl.v1',configuration=dict(environment=dict(env=dict(reward_mode='outcome'),learning_objective=dict(task={'kind':'reach_location'}))))
        current=dict(environment=dict(env=dict(reward_mode='outcome'),learning_objective=dict(task={'kind':'reach_location'},navigation_reward='distance_cost_v1')))
        with patch('tools.cleanrl_runtime.torch.load',return_value=old):
            with self.assertRaisesRegex(ValueError,'reward objective mismatch'):
                Runtime(lambda:self.fail('No environment should be created'), 'unused',{},device='cpu',synthetic=True,resume='unused.pt',run_config=current)

    def objective(self,mode='distance_cost_v1',**kwargs):
        raw=DictionaryEnv();raw.state['player'][0]=.5;raw.state['player'][2]=.5
        task=dict(kind='reach_location',room='0400300',position=[10000,10000],radius=180,horizon=512,distance_scale=4000)
        env=LearningObjective(raw,dict(gamma=.999,potential_scale=.5,task=task,navigation_reward=mode,**kwargs))
        env.reset();return raw,env

    def test_stale_tick_does_not_consume_required_hold_duration(self):
        class Delayed(FakeBackend):
            def apply(self,action):self.tick+=8;super().apply(action)
            def input_clock(self):return dict(tick=self.tick,ui_tick=self.tick*2)
        backend=Delayed();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0);self.addCleanup(env.close)
        env.reset();*_,info=env.step(np.zeros(9,np.int64))
        self.assertEqual(info['pre_input_elapsed_updates'],8)
        self.assertEqual(info['input_hold_updates'],4)
        self.assertEqual(info['total_elapsed_updates'],12)

    def test_fast_clock_releases_before_expensive_snapshot_encoding(self):
        class SlowEncoding(FakeBackend):
            def __init__(self):super().__init__();self.holding=False;self.held=[]
            def apply(self,action):super().apply(action);self.holding=True
            def release(self):self.holding=False;super().release()
            def input_clock(self):
                self.tick+=1
                return dict(tick=self.tick,ui_tick=2*self.tick,fast_input_clock=True,paused_ui=False,control_blocked=False,outcome_candidate=False)
            def read(self):
                snapshot=self.snapshot();self.held.append(self.holding);self.tick+=20
                return snapshot
        backend=SlowEncoding();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0);self.addCleanup(env.close)
        env.reset();*_,info=env.step(np.zeros(9,np.int64))
        self.assertEqual(info['input_hold_updates'],4);self.assertEqual(backend.held,[False]);self.assertTrue(info['fast_input_timing'])

    def test_potential_only_can_have_zero_advantage_for_every_unsuccessful_action(self):
        phi=torch.tensor([[-.48],[-.3],[-.5]])
        discount=[.99,.98];reward=torch.stack([discount[i]*phi[i+1]-phi[i] for i in range(2)])
        runtime=Runtime.__new__(Runtime);runtime.args=SimpleNamespace(gae_lambda=.97)
        runtime.transition_discounts=discount;runtime.transition_lambda_powers=[1.,2.]
        advantages,_=runtime.advantages(reward,-phi[:-1],torch.zeros(2,1),-phi[-1:],torch.zeros(1))
        torch.testing.assert_close(advantages,torch.zeros_like(advantages),atol=1e-7,rtol=0)

    def test_stationary_navigation_cost_is_negative_not_idle_income(self):
        for duration in (4,30,120):
            raw,env=self.objective()
            raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=duration))
            _,reward,_,_,info=env.step(0)
            self.assertLess(reward,0)
            self.assertLess(info['reward_terms']['navigation_cost'],0)

    def test_dense_cost_keeps_goal_success_and_external_horizon_distinct(self):
        raw,env=self.objective();raw.state['player'][0]=raw.state['player'][2]=1.
        _,reward,term,trunc,info=env.step(0)
        self.assertTrue(term);self.assertTrue(info['task_success']);self.assertGreater(reward,0)
        raw,env=self.objective();env.task['horizon']=1
        _,reward,term,trunc,info=env.step(0)
        self.assertFalse(term);self.assertTrue(trunc);self.assertFalse(info['task_success']);self.assertLess(reward,0)

    def test_missing_pose_keeps_cost_and_withholds_progress(self):
        raw,env=self.objective();density=env.previous_density;raw.state['player_valid'][0]=0
        _,reward,term,_,info=env.step(0)
        self.assertIsNone(info['task_distance']);self.assertFalse(term)
        self.assertLess(reward,0);self.assertEqual(env.previous_density,density)

    def test_cost_cannot_make_death_cheaper_than_worst_continuing_cost(self):
        raw,env=self.objective()
        self.assertLessEqual(env.cost_rate/-math.log(env.gamma),1.)
        with self.assertRaisesRegex(ValueError,'failure penalty'):self.objective(navigation_cost_per_second=.02)

    def test_positive_advantage_gradient_increases_selected_action_probability(self):
        logits=torch.zeros(5,requires_grad=True);distribution=torch.distributions.Categorical(logits=logits)
        loss=-distribution.log_prob(torch.tensor(1));loss.backward()
        self.assertLess(float(logits.grad[1]),0)
        self.assertTrue(all(float(logits.grad[i])>0 for i in (0,2,3,4)))

    def test_cost_is_not_capped_at_4000_and_nearer_is_better(self):
        costs=[]
        for position in (-1.,0.,.5):
            raw,env=self.objective();raw.state['player'][0]=raw.state['player'][2]=position
            env.reset();raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=30))
            info=env.step(0)[-1];costs.append(info['reward_terms']['navigation_cost'])
        self.assertLess(costs[0],costs[1]);self.assertLess(costs[1],costs[2])

    def test_stationary_cost_discount_is_independent_of_segmentation(self):
        totals=[]
        for durations in ([4]*30,[30]*4,[120]):
            raw,env=self.objective();weight=1.;total=0.
            for d in durations:
                raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=d))
                _,r,_,_,info=env.step(0);total+=weight*r;weight*=info['transition_discount']
            totals.append(total)
        np.testing.assert_allclose(totals,totals[0],atol=1e-12)

    def test_wrong_room_matching_coordinates_do_not_create_progress(self):
        raw,env=self.objective('potential_v1');raw.state['room'][:]=[.04,.002,0]
        raw.state['player'][0]=raw.state['player'][2]=1.
        _,reward,_,_,info=env.step(0)
        self.assertIsNone(info['task_distance']);self.assertFalse(info['task_success'])
        self.assertLess(reward,.001)

    def test_synchronization_updates_potential_without_counting_an_action(self):
        raw,env=self.objective('potential_v1');raw.state['player'][0]=.6
        raw.synchronize=lambda:(raw.state,0.,False,False,dict(total_elapsed_updates=30,neutral_gap=True))
        env.synchronize();previous=env.previous
        raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=0))
        _,reward,_,_,_=env.step(0)
        self.assertEqual(env.steps,1);self.assertEqual(env.previous,previous);self.assertAlmostEqual(reward,0)

    def test_gae_matches_independent_reference_with_reset_and_truncation_bootstrap(self):
        runtime=Runtime.__new__(Runtime);runtime.args=SimpleNamespace(gae_lambda=.93,gamma=.9)
        runtime.transition_discounts=[.95,.8,.7,.9];runtime.transition_lambda_powers=[.2,1.,2.,.5]
        reward=np.array([.1,.2,.3,.4]);value=np.array([1.,2.,3.,4.]);done=np.array([0.,0.,1.,0.]);next_value=5.;last=0.;expected=np.zeros(4)
        reward[1]+=.8*7.
        for i in range(3,-1,-1):
            alive=1. if i==3 else 1.-done[i+1];v=next_value if i==3 else value[i+1]
            delta=reward[i]+runtime.transition_discounts[i]*v*alive-value[i]
            last=delta+runtime.transition_discounts[i]*.93**runtime.transition_lambda_powers[i]*alive*last;expected[i]=last
        a,_=runtime.advantages(torch.tensor(reward[:,None]),torch.tensor(value[:,None]),torch.tensor(done[:,None]),torch.tensor([[next_value]]),torch.zeros(1))
        np.testing.assert_allclose(a.numpy().ravel(),expected)


if __name__=='__main__':unittest.main()
