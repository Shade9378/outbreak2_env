"""Navigation curriculum isolation and reproducible PPO boundary checks."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from src.environment.cleanrl_adapter import CleanRLActionEnv
from src.environment.navigation_curriculum import PoseOnlyObservationEnv,MovementOnlyActionEnv
from src.environment.navigation_door_actions import NavigationDoorActionEnv
from src.environment.semantic_actions import catalog
from tests.test_learning_fixes import DictionaryEnv
from tools.cleanrl_runtime import Runtime
from tools.cleanrl_env import make_factory


class NavigationCurriculumTests(unittest.TestCase):
    def test_navigation_door_subset_has_five_exact_recipes(self):
        raw=DictionaryEnv();raw.catalog=catalog();env=NavigationDoorActionEnv(raw)
        self.assertEqual(env.action_space.n,5)
        self.assertEqual([env.action(np.int64(i)) for i in range(5)],[0,5,3,4,9])
        self.assertEqual(env.catalog['actions'],[catalog()['actions'][i] for i in (0,5,3,4,9)])
        self.assertEqual(env.catalog['actions'][-1]['name'],'interact_confirm_attempt')
        self.assertNotEqual(env.catalog['sha256'],MovementOnlyActionEnv(raw).catalog['sha256'])
        with self.assertRaises(ValueError):env.action(np.int64(5))

    def test_navigation_door_factory_and_conflicting_options(self):
        with self.assertRaisesRegex(ValueError,'one restricted'):
            make_factory(dict(navigation_door_only=True,movement_only=True),synthetic=True,action_set='semantic')
        with self.assertRaisesRegex(ValueError,'semantic'):
            make_factory(dict(navigation_door_only=True),synthetic=True,action_set='raw')
        env=make_factory(dict(action_mode='tank',navigation_door_only=True,semantic_timing={'move':4}),synthetic=True,action_set='semantic')()
        try:
            env.reset();env.step(np.int64(4))
            self.assertEqual(env.interface['action_count'],5)
            self.assertEqual(env.interface['action_catalog']['source_indices'],[0,5,3,4,9])
            self.assertEqual(env.interface['action_catalog']['actions'][1]['phases'][0]['updates'],12)
            self.assertEqual(env.interface['action_catalog']['actions'][2]['phases'][0]['updates'],4)
        finally:env.close()

    def test_subset_has_only_movement_and_preserves_exact_recipes(self):
        raw=DictionaryEnv();raw.catalog=catalog();env=MovementOnlyActionEnv(raw)
        self.assertEqual(env.action_space.n,9)
        self.assertEqual([env.action(np.int64(i)) for i in range(9)],list(range(9)))
        self.assertEqual(env.catalog['actions'],catalog()['actions'][:9])
        with self.assertRaises(ValueError):env.action(np.int64(9))

    def test_pose_has_no_map_items_status_or_goal_and_keeps_origin_on_sync(self):
        raw=DictionaryEnv();raw.state['player'][:3]=[1.2,.04,1.1]
        raw.synchronize=lambda:(raw.state,0.,False,False,{})
        env=PoseOnlyObservationEnv(CleanRLActionEnv(raw),raw.description)
        first,_=env.reset();self.assertEqual(first.shape,(28,));np.testing.assert_array_equal(first[-7:-4],[0,0,0])
        raw.state['player'][0]+=.1;raw.state['player'][5]=.5
        changed,_,_,_,_=env.step(0);self.assertAlmostEqual(float(changed[-7]),1.,places=5)
        self.assertAlmostEqual(float(changed[-4]),1.,places=5)
        raw.state['map'][:]=99;raw.state['items'][:]=999;raw.state['player'][3:5]=[100,100]
        synchronized,_,_,_,_=env.synchronize()
        np.testing.assert_allclose(synchronized[-7:],changed[-7:])
        reset,_=env.reset();np.testing.assert_array_equal(reset[-7:-4],[0,0,0])
        self.assertNotIn('task',env.interface['state_schema'])

    def test_scratch_ppo_and_resume_use_small_observations_and_nine_actions(self):
        torch.set_num_threads(1)
        def factory():
            raw=DictionaryEnv();raw.catalog=catalog()
            raw.synchronize=lambda:(raw.state,0.,False,False,dict(game_counter=raw.tick))
            return PoseOnlyObservationEnv(CleanRLActionEnv(MovementOnlyActionEnv(raw)),raw.description)
        overrides=dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            Runtime(factory,root/'first',overrides,device='cpu',synthetic=True).run()
            Runtime(factory,root/'second',overrides,device='cpu',synthetic=True,resume=root/'first/last.pt').run()
            saved=torch.load(root/'second/last.pt',map_location='cpu',weights_only=True)
            self.assertTrue(saved['interface']['pose_only']);self.assertEqual(saved['interface']['action_count'],9)
            self.assertEqual(tuple(saved['agent']['actor.0.weight'].shape),(64,28))
            self.assertNotIn('actor_warm_start',saved['configuration'])

    def test_navigation_door_ppo_head_and_old_preset_rejection(self):
        torch.set_num_threads(1)
        def factory(wrapper):
            def build():
                raw=DictionaryEnv();raw.catalog=catalog()
                raw.synchronize=lambda:(raw.state,0.,False,False,dict(game_counter=raw.tick))
                return PoseOnlyObservationEnv(CleanRLActionEnv(wrapper(raw)),raw.description)
            return build
        overrides=dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);small=factory(NavigationDoorActionEnv)
            Runtime(small,root/'first',overrides,device='cpu',synthetic=True).run()
            Runtime(small,root/'second',overrides,device='cpu',synthetic=True,resume=root/'first/last.pt').run()
            saved=torch.load(root/'second/last.pt',map_location='cpu',weights_only=True)
            self.assertEqual(saved['interface']['action_count'],5)
            self.assertEqual(tuple(saved['agent']['actor.4.weight'].shape),(5,64))
            with self.assertRaisesRegex(ValueError,'interface mismatch'):
                Runtime(factory(MovementOnlyActionEnv),root/'wrong',overrides,device='cpu',synthetic=True,resume=root/'first/last.pt').run()


if __name__=='__main__':unittest.main()
