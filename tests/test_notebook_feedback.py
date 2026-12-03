"""Extra prompt actions cannot overwrite the existing motion feedback channels."""
import unittest
from gymnasium import spaces
from tests.test_navigation_feedback import fixture
from src.environment.notebook_feedback import NotebookFeedbackEnv


class NotebookFeedbackTests(unittest.TestCase):
    def test_expanded_contract_restored_and_extra_action_does_not_write_pose_delta(self):
        _,base=fixture(False);base.action_space=spaces.Discrete(7)
        base.interface=dict(base.interface,action_count=7,
            action_catalog=dict(base.interface['action_catalog'],version='outbreak.navigation_prompt.v1'))
        original=base.interface;env=NotebookFeedbackEnv(base);env.reset()
        obs=env.process(6,base.synchronize())[0]
        self.assertIs(base.interface,original);self.assertEqual(env.action_space.n,7)
        self.assertEqual(obs.shape,(72,))
        self.assertTrue((obs.reshape(4,18)[-1,7:]==0).all())


if __name__=='__main__':unittest.main()
