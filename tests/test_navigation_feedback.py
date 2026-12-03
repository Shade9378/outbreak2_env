"""Action-conditioned motion feedback stays causal and preserves control/reward."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.environment.cleanrl_adapter import CleanRLActionEnv
from src.environment.navigation_curriculum import PoseOnlyObservationEnv
from src.environment.navigation_door_actions import NavigationDoorActionEnv
from src.environment.navigation_feedback import NavigationFeedbackEnv
from src.environment.semantic_actions import catalog
from tests.test_learning_fixes import DictionaryEnv
from tools.bounded_log import navigation_pose
from tools.cleanrl_runtime import Runtime
from tools.compare_turning_ppo import learning_settings


def fixture(feedback=True):
    raw=DictionaryEnv();raw.catalog=catalog();raw.last_action=None
    raw.info=dict(total_elapsed_updates=12,semantic_phases=[dict(input_applied=True)],diagnostics={})
    def step(action):
        raw.last_action=int(action)
        return raw.state,.75,False,False,dict(raw.info)
    raw.step=step;raw.synchronize=lambda:(raw.state,.75,False,False,dict(raw.info))
    base=PoseOnlyObservationEnv(CleanRLActionEnv(NavigationDoorActionEnv(raw)),raw.description)
    return raw,NavigationFeedbackEnv(base) if feedback else base


class NavigationFeedbackTests(unittest.TestCase):
    def test_same_pose_distinguishes_wait_from_unsuccessful_forward(self):
        raw,env=fixture();env.reset()
        wait=env.step(np.int64(0))[0].reshape(4,18)[-1]
        env.reset();forward=env.step(np.int64(1))[0].reshape(4,18)[-1]
        np.testing.assert_array_equal(wait[:7],forward[:7])
        self.assertEqual(wait[7],1.)
        self.assertEqual(forward[8],1.)
        self.assertEqual(wait[15],0.)
        self.assertEqual(forward[15],1.)

    def test_latched_failed_forward_time_survives_turn_until_motion(self):
        raw,env=fixture();env.reset();env.step(np.int64(1));env.step(np.int64(1))
        row=env.step(np.int64(2))[0].reshape(4,18)[-1,7:]
        self.assertAlmostEqual(row[9],.08)
        self.assertEqual(row[8],0.)
        raw.state['player'][0]=.0001
        row=env.step(np.int64(1))[0].reshape(4,18)[-1,7:]
        self.assertAlmostEqual(row[5],.001,places=6)
        self.assertEqual(row[9],0.)

    def test_no_false_forward_failure_for_unapplied_blocked_or_invalid_input(self):
        for mode in ('unapplied','blocked','invalid_position','zero_time'):
            raw,env=fixture();env.reset()
            if mode=='unapplied':raw.info['semantic_phases']=[dict(input_applied=False)]
            if mode=='blocked':raw.info['diagnostics']['control_blocked']=True
            if mode=='invalid_position':raw.state['player_valid'][0]=0
            if mode=='zero_time':raw.info['total_elapsed_updates']=0
            row=env.step(np.int64(1))[0].reshape(4,18)[-1,7:]
            self.assertEqual(row[8],0.)
            self.assertEqual(row[10],0.)

    def test_vertical_motion_is_not_labeled_as_failed_forward(self):
        raw,env=fixture();env.reset();env.step(np.int64(1))
        raw.state['player'][1]=.0001
        feedback=env.step(np.int64(1))[0].reshape(4,18)[-1,7:]
        self.assertEqual(feedback[8],0.)
        self.assertEqual(feedback[9],0.)

    def test_wrapper_preserves_actions_rewards_and_episode_boundaries(self):
        raw,env=fixture();obs,_=env.reset()
        self.assertEqual(obs.shape,(72,))
        obs,reward,term,trunc,_=env.step(np.int64(1))
        self.assertEqual(raw.last_action,5)
        self.assertEqual(reward,.75);self.assertFalse(term);self.assertFalse(trunc)
        reset,_=env.reset()
        self.assertTrue(np.all(reset.reshape(4,18)[:,7:]==0))
        synced=env.synchronize()[0].reshape(4,18)[-1,7:]
        self.assertEqual(synced[10],0.)

    def test_pose_logging_reads_pose_not_new_feedback_fields(self):
        raw,env=fixture();env.reset();raw.state['player'][0]=.001
        obs=env.step(np.int64(1))[0]
        pose=navigation_pose(obs,env.interface)
        self.assertAlmostEqual(pose[0],.01,places=6)
        self.assertEqual(len(pose),7)

    def test_v4_changes_only_observation_configuration(self):
        a,pa=learning_settings(Path('data/tasks/restaurant_door_reward_v3.json'))
        b,pb=learning_settings(Path('data/tasks/restaurant_door_feedback_v4.json'))
        self.assertEqual(a,b);self.assertEqual(pa,pb)

    def test_old_pose_checkpoint_cannot_silently_resume_into_new_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            args=dict(total_timesteps=4,num_steps=4,num_minibatches=1,update_epochs=1,clip_vloss=False)
            Runtime(lambda:fixture(False)[1],root/'old',args,device='cpu',synthetic=True).run()
            with self.assertRaisesRegex(ValueError,'interface mismatch'):
                Runtime(lambda:fixture(True)[1],root/'new',args,device='cpu',synthetic=True,
                    resume=root/'old/last.pt').run()

    def test_pinned_ppo_synthetic_integration_with_new_layout_and_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            result=Runtime(lambda:fixture()[1],output,dict(total_timesteps=4,num_steps=4,
                num_minibatches=1,update_epochs=1,clip_vloss=False),device='cpu',synthetic=True,
                run_config=dict(optimization_diagnostics=True)).run()
            self.assertEqual(result['status'],'complete')
            rows=[json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
            credits=[row for row in rows if row['kind']=='credit_assignment']
            self.assertEqual(len(credits),4)
            self.assertTrue(all(len(row['navigation_pose'])==7 and len(row['navigation_feedback'])==11 for row in credits))


if __name__=='__main__':unittest.main()
