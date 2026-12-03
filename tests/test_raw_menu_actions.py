from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from src.environment.actions import apply,from_input
from src.environment.cleanrl_adapter import CleanRLActionEnv
from src.environment.synthetic import SyntheticEnv
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime
from tests.test_learning_pipeline import binding


class RawMenuTests(unittest.TestCase):
    def test_evaluation_restores_checkpoint_action_preset_without_changing_connection(self):
        from tools.run_policy import checkpoint_action_config
        original=dict(port=28111,raw_menu_buttons=False,exclude_raw_pause=False)
        result=checkpoint_action_config(original,dict(environment=dict(raw_menu_buttons=True,exclude_raw_pause=True)))
        self.assertEqual(result,dict(port=28111,raw_menu_buttons=True,exclude_raw_pause=True))
        self.assertFalse(original['raw_menu_buttons'])
    def test_training_inventory_preset_does_not_expose_pause_options(self):
        env=CleanRLActionEnv(SyntheticEnv(raw_menu_buttons=True,exclude_raw_pause=True))
        self.addCleanup(env.close)
        self.assertEqual(env.action_space.n,4608)
        self.assertEqual(env.encoding,'raw_tank_with_inventory')
        for encoded in range(env.action_space.n):
            action=env.action(encoded)
            self.assertEqual(action.shape,(10,))
            self.assertEqual(env.encode_tank(action),encoded)
    def test_extended_tank_encoding_is_lossless_and_keeps_start_select(self):
        env=CleanRLActionEnv(SyntheticEnv(raw_menu_buttons=True))
        self.addCleanup(env.close)
        self.assertEqual(env.action_space.n,9216)
        self.assertEqual(env.encoding,'raw_tank_with_menus')
        for encoded in range(env.action_space.n):
            decoded=env.action(encoded)
            self.assertEqual(CleanRLActionEnv.encode_tank(decoded),encoded)
        self.assertEqual(env.action(256).tolist(),[0]+[0]*8+[1,0])
        self.assertEqual(env.action(512).tolist(),[0]+[0]*9+[1])

    def test_extended_buttons_reach_only_the_owned_pad(self):
        pad=Mock()
        buttons=SimpleNamespace(XUSB_GAMEPAD_START=1,XUSB_GAMEPAD_BACK=2)
        controller=SimpleNamespace(pad=pad,vg=SimpleNamespace(XUSB_BUTTON=buttons),apply=Mock())
        apply(controller,[0]+[0]*8+[1,1],'tank',True)
        self.assertEqual([c.kwargs['button'] for c in pad.press_button.call_args_list],[1,2])
        controller.apply.assert_not_called()
        self.assertEqual(pad.reset.call_count,1)
        apply(controller,[0]*11,'tank',True)
        self.assertEqual(pad.reset.call_count,2)

    def test_demonstration_conversion_preserves_menu_buttons(self):
        b=binding();b['raw_menu_buttons']=True
        b['channels'].update(start=dict(path=['buttons',12]),select=dict(path=['buttons',13]))
        action=from_input(dict(buttons=[0]*12+[1,1],axes=[0,0]),b)
        self.assertEqual(action.tolist(),[0]+[0]*8+[1,1])
        b['exclude_raw_pause']=True
        with self.assertRaisesRegex(ValueError,'Pause input'):from_input(dict(buttons=[0]*12+[1,1],axes=[0,0]),b)

    def test_extended_raw_spaces_run_upstream_ppo(self):
        torch.set_num_threads(1)
        for mode,encoding in (('tank','raw_tank_with_menus'),('modern','raw_modern_with_menus')):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                factory=make_factory(dict(action_mode=mode,raw_menu_buttons=True),synthetic=True)
                result=Runtime(factory,Path(directory)/'run',dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1),
                    continuous=mode=='modern',device='cuda' if torch.cuda.is_available() else 'cpu',synthetic=True).run()
                self.assertEqual(result['updates_this_run'],2)
                state=torch.load(Path(directory)/'run/last.pt',map_location='cpu',weights_only=True)
                self.assertEqual(state['interface']['action_encoding'],encoding)

    def test_legacy_raw_checkpoint_cannot_silently_change_button_meanings(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);settings=dict(total_timesteps=4,num_steps=4,num_minibatches=1,update_epochs=1)
            old=make_factory(dict(action_mode='tank'),synthetic=True)
            Runtime(old,root/'old',settings,device='cpu',synthetic=True).run()
            new=make_factory(dict(action_mode='tank',raw_menu_buttons=True),synthetic=True)
            with self.assertRaisesRegex(ValueError,'interface mismatch'):
                Runtime(new,root/'new',settings,device='cpu',synthetic=True,resume=root/'old/last.pt').run()
