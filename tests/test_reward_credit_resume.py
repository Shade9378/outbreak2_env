"""Keep optimized samples separate from interrupted live interactions."""
import unittest
from tools.resume_reward_credit import remaining_training


class RewardCreditResumeTests(unittest.TestCase):
    def test_discarded_rollout_not_counted_as_optimized(self):
        saved=dict(arguments=dict(num_steps=128),updates=10,global_step=1407)
        self.assertEqual(remaining_training(saved),dict(optimized_before=1280,discarded_before=127,
            remaining=768,target_optimized=2048,projected_live_total=2175))

    def test_invalid_or_completed_budget_rejected(self):
        for updates,step in ((16,2048),(10,1000)):
            with self.assertRaises(ValueError):
                remaining_training(dict(arguments=dict(num_steps=128),updates=updates,global_step=step))


if __name__=='__main__':unittest.main()
