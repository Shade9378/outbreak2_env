import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from src.environment.lean_navigation import PoseEncoder,LeanNavigationBackend
from src.environment.observations import ObservationEncoder,PLAYER_FIELDS
from src.environment.outbreak_env import OutbreakEnv
from tests.test_outbreak_env import FakeBackend
from tools.cleanrl_env import validate_config


class LeanSamplerTests(unittest.TestCase):
    def test_solved_gate_recovery_uses_original_host_path(self):
        from src.environment.semantic_actions import SemanticActionEnv
        class Backend(FakeBackend):
            config={'native_batch':True}
            def snapshot(self,**kwargs):
                return super().snapshot(diagnostics=dict(control_blocked=False,ui=dict(valid=True,active=False),
                    player_action_valid=True,player_action=[1,0,11],notebook_gate=dict(gate_solved=True)),**kwargs)
            def prepare_batch(self,*args):raise AssertionError('Post-goal recovery was batched')
        from gymnasium import spaces
        backend=Backend();backend.action_space=spaces.MultiDiscrete([9]+[2]*8)
        env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        result=env.step(np.int64(0))
        self.assertFalse(result[2] or result[3]);self.assertGreater(result[4]['total_elapsed_updates'],0)

    def test_notebook_door_reward_inputs_match_full_encoder(self):
        room=dict(doors=[dict(field_0x30_raw=0,polygon_xz=[[0,0],[100,0],[0,100]],vertical_interval=[-45,430])])
        full=ObservationEncoder({'rooms':{'0400300':room}});lean=PoseEncoder(full,doors=True)
        sample=dict(resource_scenario=40,resource_room=3,resource_variant=0,door_phase_0=2,door_activity_0=1,door_hp_3_0=500,door_locks_3=0)
        for phase in (None,0,1,2,3):
            sample['door_phase_0']=phase
            expected=full.encode(sample);actual=lean.encode(sample)
            for key in actual:np.testing.assert_array_equal(actual[key],expected[key])

    def test_spawn_sentinels_keep_original_item_eligibility_and_force_full_checks(self):
        backend=LeanNavigationBackend.__new__(LeanNavigationBackend);backend.setup_enabled=True;backend.native_sentinel_clear=False
        values=dict(room_start=3,room_end=3)
        values.update({f'e{i}':0 for i in range(50)})
        for i in range(1,256):values.update({f'i{i}':0,f'c{i}':0,f'n{i}':i})
        backend.sentinels=[];backend.client=SimpleNamespace(read=lambda _:values);backend.cached_values={'old':1}
        with patch('src.environment.navigation_setup.NavigationSetupBackend.suppress') as full:
            values.update(i1=1,n1=2)
            backend.suppress();full.assert_not_called()
            values['n1']=1;backend.suppress();full.assert_called_once();self.assertIsNone(backend.cached_values)
            full.reset_mock();values['i1']=0;values['e0']=1;backend.suppress();full.assert_called_once()

    def test_pose_encoding_matches_full_encoder_for_valid_and_reused_player(self):
        full=ObservationEncoder({'rooms':{}});lean=PoseEncoder(full)
        sample={k:0 for k in PLAYER_FIELDS}
        sample.update(player_allocated=1,player_allocated_start=1,position_a=12345.25,position_height=-45.,position_b=-567.5,
            heading=-12345,health=2000,virus=15000,resource_scenario=40,resource_room=3,resource_variant=0)
        for key in ('action_category','action_id','action_phase','resource_scenario','resource_room','resource_variant'):sample[key+'_start']=sample[key]
        for invalid in (False,True):
            sample['action_id_start']=1 if invalid else 0
            expected=full.encode(sample);actual=lean.encode(sample)
            self.assertEqual(set(actual),{'player','player_valid','room','room_valid'})
            for key in actual:np.testing.assert_array_equal(actual[key],expected[key])

    def test_lean_mode_cannot_be_enabled_for_full_or_visual_state_contracts(self):
        with self.assertRaisesRegex(ValueError,'guarded pose'):validate_config({'lean_navigation':True},'semantic')
        with self.assertRaisesRegex(ValueError,'require the lean'):validate_config({'native_batch':True},'semantic')

    def test_prepared_phase_is_consumed_without_reapplying_input(self):
        class Backend(FakeBackend):
            def snapshot(self,**kwargs):return super().snapshot(diagnostics={'ui_tick':2*self.tick,'ui':{'valid':True,'kind':0},'control_blocked':False},**kwargs)
            def take_prepared(self,action,updates):return dict(values={},timing=dict(start_game=0,end_game=4,start_ui=0,end_ui=8),guard=0,final=True)
            def prepared_snapshot(self,*args):self.tick=4;return self.snapshot()
            def apply(self,action):raise AssertionError('Native phase replayed')
        backend=Backend();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0);self.addCleanup(env.close)
        env.reset();info=env.step(np.zeros(9,np.int64))[4]
        self.assertEqual(info['total_elapsed_updates'],4);self.assertEqual(info['input_hold_ui_ticks'],8)
        self.assertEqual(info['episode_steps'],1)

    def test_prepared_phase_must_match_exact_semantic_recipe(self):
        backend=LeanNavigationBackend.__new__(LeanNavigationBackend)
        backend.prepared=[dict(action=[0]*9,updates=4)]
        with self.assertRaisesRegex(RuntimeError,'does not match'):backend.take_prepared(np.ones(9),4)


if __name__=='__main__':unittest.main()
