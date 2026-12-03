import unittest
import struct
import numpy as np
from src.environment.outbreak_env import OutbreakEnv
from tests.test_outbreak_env import FakeBackend


class TimedBackend(FakeBackend):
    consumer_timing=True
    def __init__(self,status=10):super().__init__();self.status=status;self.timed=[]
    def apply_timed(self,action,updates,ui_clock=False):
        self.timed.append((updates,ui_clock));self.tick=3;return 17
    def input_clock(self):
        return dict(tick=self.tick,ui_tick=2*self.tick,control_blocked=False,outcome_candidate=False)
    def input_timing(self,packet):
        self.tick=12
        return dict(status=self.status,start_game=3,end_game=7,start_ui=6,end_ui=14)
    def snapshot(self,**kwargs):
        return super().snapshot(diagnostics=dict(ui_tick=2*self.tick,ui=dict(valid=True,kind=0)),**kwargs)


class NativeInputTimingTests(unittest.TestCase):
    def test_native_extra_buttons_are_published_in_one_command(self):
        from types import SimpleNamespace
        from src.environment.telemetry_backend import TelemetryBackend
        published=[]
        controller=SimpleNamespace(vg=SimpleNamespace(XUSB_BUTTON=SimpleNamespace(XUSB_GAMEPAD_START=16)),pending_buttons=0)
        controller.apply=lambda action:published.append(controller.pending_buttons+(4096 if action[1] else 0))
        backend=TelemetryBackend.__new__(TelemetryBackend);backend.config={'input_boundary':'native_poll_gate_v1'}
        backend.controller=controller;backend.mode='tank';backend.raw_menu_buttons=False;backend.exclude_raw_pause=False
        backend.extra_buttons=('START',);backend.apply(np.array([0,1,0,0,0,0,0,0,0]))
        self.assertEqual(published,[4112]);self.assertEqual(controller.pending_buttons,0)

    def test_native_traversal_uses_remaining_transition_deadline(self):
        from types import SimpleNamespace
        class Gated(FakeBackend):
            native_boundary=True
            def __init__(self):
                super().__init__();self.controller=SimpleNamespace(boundary=True,set_boundary=lambda _:None)
                self.config={'reset':{'verify_clock_reload':True}}
            def boundary_advance(self,**kwargs):self.wait_budget=kwargs['timeout']
        backend=Gated();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0,transition_timeout=30)
        self.addCleanup(env.close);env.reset()
        backend.tick=5;blocked=backend.snapshot(diagnostics={'control_blocked':True})
        backend.tick=9;free=backend.snapshot(diagnostics={'control_blocked':False})
        backend.sequence=[blocked,free]
        self.assertFalse(env.step(np.zeros(9,np.int64))[3])
        self.assertGreater(backend.wait_budget,3);self.assertLessEqual(backend.wait_budget,30)

    def test_native_completion_wait_keeps_continuous_hold_in_tick_chunks(self):
        from types import SimpleNamespace
        class Gated(TimedBackend):
            native_boundary=True
            def __init__(self):
                super().__init__();self.controller=SimpleNamespace(boundary=True,set_boundary=lambda _:None)
                self.config={'reset':{'verify_clock_reload':True}}
            def read(self):return self.snapshot()
            def apply_timed(self,action,updates,ui_clock=False):
                self.timed.append((updates,ui_clock));self.start=self.tick;self.tick+=updates;return len(self.timed)
            def input_timing(self,packet):
                return dict(status=26,start_game=self.start,end_game=self.tick,start_ui=2*self.start,end_ui=2*self.tick)
        backend=Gated();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0)
        self.addCleanup(env.close);env.reset()
        info=env.step(np.zeros(9,np.int64),completion=lambda state:state.tick>=7)[4]
        self.assertEqual([x[0] for x in backend.timed],[4,1,1,1])
        self.assertEqual(info['input_hold_updates'],7);self.assertEqual(info['completion_wait_updates'],3)
        self.assertEqual(info['input_start_tick'],0)

    def test_native_gate_ack_and_watchdog_fault_are_not_silent(self):
        from src.environment.local_controller import LocalController
        controller=LocalController.__new__(LocalController);controller.memory=bytearray(96);controller.packet=17
        struct.pack_into('<IIffIIfI',controller.memory,56,17,26,3,7,6,14,7,14)
        self.assertEqual(controller.boundary_wait()['end_ui'],14)
        struct.pack_into('<I',controller.memory,60,4)
        with self.assertRaisesRegex(RuntimeError,'watchdog'):controller.boundary_wait()

    def test_invalid_interruption_timestamp_still_fails_closed(self):
        class Invalid(TimedBackend):
            def input_clock(self):return dict(tick=self.tick,ui_tick=2*self.tick,control_blocked=True,outcome_candidate=False)
            def input_interruption(self,packet):return dict(reason='navigation_setup_suppression',tick=-1,ui_tick=8)
        backend=Invalid(status=9);env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0)
        self.addCleanup(env.close);env.reset()
        with self.assertRaisesRegex(RuntimeError,'interruption clock'):env.step(np.zeros(9,np.int64))
        with self.assertRaisesRegex(RuntimeError,'reset'):env.step(np.zeros(9,np.int64))

    def test_backend_cancellation_returns_partial_input_without_waiting_for_stale_packet(self):
        class Cancelled(TimedBackend):
            def input_clock(self):return dict(tick=self.tick,ui_tick=2*self.tick,control_blocked=True,outcome_candidate=False)
            def input_interruption(self,packet):return dict(reason='navigation_setup_suppression',tick=4,ui_tick=8)
        backend=Cancelled(status=9);env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0,step_timeout=.02)
        self.addCleanup(env.close);env.reset();_,_,_,trunc,info=env.step(np.zeros(9,np.int64))
        self.assertFalse(trunc);self.assertTrue(info['input_interrupted'])
        self.assertEqual(info['input_release_tick'],4);self.assertEqual(info['input_hold_updates'],1)
        self.assertEqual(info['input_hold_ui_ticks'],2);self.assertFalse(info['fast_input_timing'])
        from gymnasium.spaces import MultiDiscrete
        from src.environment.semantic_actions import SemanticActionEnv
        backend=Cancelled(status=9);backend.action_space=MultiDiscrete([9]+[2]*8)
        macro=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0,step_timeout=.02))
        self.addCleanup(macro.close);macro.reset();info=macro.step(np.int64(8))[4]
        self.assertTrue(info['input_interrupted']);self.assertEqual(len(backend.timed),1)
        self.assertEqual(len(info['semantic_phases']),1)

    def test_adapter_result_needs_matching_packet_and_stable_sequence(self):
        from src.environment.local_controller import LocalController
        controller=LocalController.__new__(LocalController);controller.memory=bytearray(96)
        struct.pack_into('<IIffIIfI',controller.memory,56,17,10,3,7,6,14,9,18)
        self.assertIsNone(controller.timing(18))
        struct.pack_into('<I',controller.memory,52,1)
        self.assertIsNone(controller.timing(17))
        struct.pack_into('<I',controller.memory,52,2)
        self.assertEqual(controller.timing(17)['end_ui'],14)

    def test_semantic_turn_collects_neutral_motion_until_idle(self):
        from src.environment.semantic_actions import SemanticActionEnv
        class Moving(FakeBackend):
            from gymnasium.spaces import MultiDiscrete
            action_space=MultiDiscrete([9]+[2]*8)
            def __init__(self):super().__init__();self.motion=False;self.until=0
            def apply(self,action):
                if action[0]:self.motion=True;self.until=10000
                elif self.motion:self.until=self.tick+2
                super().apply(action)
            def snapshot(self,**kwargs):
                kwargs['diagnostics']=dict(player_action=[1,2,2] if self.motion and self.tick<self.until else [1,0,11],
                    player_action_valid=True,ui=dict(valid=True,active=False),control_blocked=False)
                return super().snapshot(**kwargs)
        backend=Moving();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset();info=env.step(np.int64(3))[4]
        self.assertEqual(info['diagnostics']['player_action'],[1,0,11])
        self.assertGreaterEqual(info['movement_settle_updates'],2)
        self.assertTrue(any(phase['reason']=='movement_release_settle' for phase in info['semantic_phases']))

    def test_native_expiry_survives_delayed_host_observation(self):
        backend=TimedBackend();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0)
        self.addCleanup(env.close);env.reset();info=env.step(np.zeros(9,np.int64))[4]
        self.assertEqual(info['input_start_tick'],3);self.assertEqual(info['input_release_tick'],7)
        self.assertEqual(info['input_hold_updates'],4);self.assertEqual(info['input_hold_ui_ticks'],8)
        self.assertGreater(info['post_input_elapsed_updates'],0)
        self.assertEqual(info['input_duration_anchor'],'native_consumer_v1')
        self.assertEqual(backend.timed,[(4,False)])

    def test_native_clock_error_fails_closed_and_releases(self):
        backend=TimedBackend(status=4);env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0)
        self.addCleanup(env.close);env.reset();before=backend.released
        with self.assertRaisesRegex(RuntimeError,'Native input timer rejected'):
            env.step(np.zeros(9,np.int64))
        self.assertGreater(backend.released,before)
        with self.assertRaisesRegex(RuntimeError,'reset'):env.step(np.zeros(9,np.int64))


if __name__=='__main__':unittest.main()
