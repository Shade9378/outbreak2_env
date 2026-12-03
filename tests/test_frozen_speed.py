import copy
import unittest
from tools.summarize_frozen_speed import compare_traces,exact_paired_p,pose_error


class FrozenSpeedTests(unittest.TestCase):
    def test_exactness_rejects_matching_actions_with_pose_or_reward_drift(self):
        from tools.summarize_spatial_retest import exact
        rows=[dict(step=1,action=1,observation=[0.],next_pose=[0.,0.,0.,0.,1.],elapsed_updates=16,phases=[],reward=1.)]
        self.assertTrue(exact(compare_traces(rows,rows),1))
        moved=copy.deepcopy(rows);moved[0]['next_pose'][0]=.001
        self.assertFalse(exact(compare_traces(rows,moved),1))
        rewarded=copy.deepcopy(rows);rewarded[0]['reward']=1.000001
        self.assertFalse(exact(compare_traces(rows,rewarded),1))

    def test_equal_outcomes_have_no_evidence_of_a_rate_difference(self):
        self.assertEqual(exact_paired_p(0,0),1)
        self.assertEqual(exact_paired_p(2,2),1)
        self.assertAlmostEqual(exact_paired_p(6,0),.03125)

    def test_common_prefix_motion_drift_precedes_policy_action_divergence(self):
        slow=[dict(step=i,action=1,observation=[0.,0.],next_pose=[0.,0.,0.,0.,1.],elapsed_updates=12,phases=[]) for i in range(1,4)]
        fast=copy.deepcopy(slow);fast[0]['next_pose'][0]=.01
        fast[1]['observation'][0]=.01;fast[2]['action']=2
        result=compare_traces(slow,fast)
        self.assertEqual(result['common_action_prefix'],2)
        self.assertEqual(result['first_different_action'],3)
        self.assertEqual(result['first_different_observation']['step'],2)
        self.assertEqual(result['first_common_prefix_pose_drift']['step'],1)

    def test_elapsed_feedback_difference_is_not_reported_as_spatial_drift(self):
        slow=[dict(step=1,action=0,observation=[0.,0.],next_pose=[0.,0.,0.,0.,1.],elapsed_updates=4,phases=[])]
        fast=copy.deepcopy(slow);fast[0]['observation'][1]=.1;fast[0]['elapsed_updates']=5
        result=compare_traces(slow,fast)
        self.assertIsNone(result['first_common_prefix_pose_drift'])
        self.assertEqual(result['common_prefix_elapsed_differences'],1)
        self.assertAlmostEqual(pose_error([0,0,0,0,1],[0,0,0,0,-1])['heading_degrees'],180)


if __name__=='__main__':unittest.main()
