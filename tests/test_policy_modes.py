"""Sensor isolation and named action execution without live game control."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from gymnasium import spaces
from src.environment.outbreak_env import OutbreakEnv
from src.environment.semantic_actions import SemanticActionEnv, catalog, recipes, ACTION_COUNT
from tests.test_outbreak_env import FakeBackend


class Backend(FakeBackend):
    action_space = spaces.MultiDiscrete([9]+[2]*8)
    def __init__(self):
        super().__init__()
        self.actions = []
        self.extras = ()
    def apply(self, action):
        self.actions.append((action.copy(), self.extras))
        super().apply(action)
    def set_extra_buttons(self, buttons):
        self.extras = tuple(buttons)
    def release(self):
        self.extras = ()
        super().release()


class PolicyModesTests(unittest.TestCase):
    def test_pixel_capture_rejects_focus_loss_before_and_during_grab(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.environment.capture import PixelCapture
        for sequence,grab_count in (([8],0),([7,8],1)):
            capture=PixelCapture.__new__(PixelCapture);capture.hwnd=7
            capture.capture=SimpleNamespace(foreground=Mock(side_effect=sequence),region=Mock(return_value={}))
            capture.screen=SimpleNamespace(grab=Mock(return_value=object()))
            with self.assertRaisesRegex(RuntimeError,'lost focus'):capture()
            self.assertEqual(capture.screen.grab.call_count,grab_count)

    def setUp(self):
        torch.set_num_threads(1)

    def test_visual_history_has_no_telemetry_even_when_it_changes(self):
        from src.environment.cleanrl_adapter import CleanRLActionEnv,CleanRLObservationEnv
        from src.environment.synthetic import SyntheticEnv
        pixels=np.full((1,48,64),128,np.uint8)
        env=CleanRLObservationEnv(CleanRLActionEnv(SyntheticEnv()),{},'visual',2,lambda:pixels)
        a=env.observation({'toy':np.array([1,2])},fresh=True)
        b=env.observation({'secret':np.array([np.nan,99999])},fresh=True)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.shape,(6144,))
        self.assertIsNone(env.interface['state_schema'])
        env.close()

    def test_named_sequences_and_elapsed_time(self):
        backend = Backend()
        base = OutbreakEnv(backend, reward_mode='zero', poll_interval=0)
        env = SemanticActionEnv(base)
        env.reset()
        index = next(i for i,r in enumerate(recipes()) if r['name']=='attack_auto_attempt')
        _,reward,term,trunc,info = env.step(index)
        self.assertEqual([a.tolist() for a,e in backend.actions],[p['action'] for p in recipes()[index]['phases']])
        self.assertEqual(info['total_elapsed_updates'],29)
        self.assertEqual(base.updates_per_action,4)
        self.assertEqual(reward,0)
        self.assertFalse(term or trunc)
        env.close()

    def test_all_recipes_including_inventory_start(self):
        backend = Backend()
        env = SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        env.reset()
        for i in range(ACTION_COUNT):
            env.step(i)
        self.assertTrue(any(extra==('START',) for action,extra in backend.actions))
        self.assertEqual(backend.extras,())
        env.close()

    def test_macro_stops_at_terminal_and_releases_on_interrupt(self):
        backend = Backend()
        env = SemanticActionEnv(OutbreakEnv(backend,reward_mode='outcome',poll_interval=0))
        env.reset()
        backend.sequence=[backend.snapshot(success=True)]
        index=next(i for i,r in enumerate(recipes()) if r['name']=='attack_auto_attempt')
        _,reward,term,_,info=env.step(index)
        self.assertTrue(term)
        self.assertEqual(reward,1)
        self.assertEqual(len(info['semantic_phases']),1)
        env.close()
        backend=Backend()
        env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero'),stop_requested=lambda:True)
        env.reset()
        with self.assertRaises(KeyboardInterrupt):env.step(index)
        self.assertFalse(backend.actions)
        self.assertGreater(backend.released,0)
        env.close()

    def test_catalog_identity_includes_timing(self):
        self.assertNotEqual(catalog()['sha256'],catalog({'ready':8})['sha256'])
        with self.assertRaises(ValueError):catalog({'ready':0})
        with self.assertRaises(ValueError):catalog({'typo':4})
