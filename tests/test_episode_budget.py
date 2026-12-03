"""Budget stopping retains a complete PPO update and the latest weights."""
from pathlib import Path
import tempfile
import unittest
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime
from tools.episode_budget import EpisodeBudgetMixin,episode_progress


class BudgetRuntime(EpisodeBudgetMixin,Runtime):pass


class EpisodeBudgetTests(unittest.TestCase):
    def test_plateau_and_target_take_precedence(self):
        rows=[dict(task_success=False) for _ in range(30)]
        self.assertEqual(episode_progress(rows,50)['stop_reason'],'pickup_success_plateau')
        self.assertEqual(episode_progress(rows,30)['stop_reason'],'episode_target')
        rows[20]['task_success']=True
        self.assertIsNone(episode_progress(rows,50)['stop_reason'])
    def test_final_stage_progress_does_not_require_an_immediate_full_clear(self):
        rows=[dict(task_success=False,task_milestones=['restaurant_door','restaurant_entry']) for _ in range(10)]
        rows += [dict(task_success=False,task_milestones=['restaurant_door','restaurant_entry','notebook_acquired','notebook_read_exit']) for _ in range(20)]
        self.assertIsNone(episode_progress(rows,100,final_stage=True)['stop_reason'])
        rows += rows[-10:]
        self.assertEqual(episode_progress(rows,100,final_stage=True)['stop_reason'],'milestone_progress_plateau')
        self.assertEqual(episode_progress(rows,100)['stop_reason'],'pickup_success_plateau')
    def test_explicit_full_budget_does_not_stop_at_learning_plateau(self):
        with tempfile.TemporaryDirectory() as tmp:
            factory=make_factory(dict(action_mode='tank'),synthetic=True,action_set='semantic')
            runtime=BudgetRuntime(factory,Path(tmp)/'run',dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1),synthetic=True,device='cpu')
            runtime.configure_episode_budget(100,plateau_stop=False)
            runtime.episodes=[dict(task_success=False) for _ in range(30)]
            runtime.interactions=8;runtime.updates=2
            from unittest.mock import patch
            with patch.object(Runtime,'after_update'):
                runtime.after_update({})
            self.assertIsNone(runtime.curriculum_stop_reason)
            self.assertEqual(runtime.curriculum_progress['plateau_would_stop'],'pickup_success_plateau')
            runtime.log.close();runtime.metrics.close()

    def test_budget_saves_completed_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            factory=make_factory(dict(action_mode='tank'),synthetic=True,action_set='semantic')
            runtime=BudgetRuntime(factory,Path(tmp)/'run',dict(total_timesteps=128,num_steps=8,num_minibatches=1,update_epochs=1),
                synthetic=True,device='cpu',env_factories=[factory,factory])
            runtime.configure_episode_budget(2);result=runtime.run()
            self.assertEqual(result['status'],'stopped');self.assertGreaterEqual(len(result['episodes']),2)
            self.assertGreaterEqual(result['updates_this_run'],1)
            self.assertEqual(result['checkpoint_saved_step'],runtime.interactions)
            self.assertEqual(runtime.interactions%16,0)
            self.assertEqual(runtime.curriculum_stop_reason,'episode_target')
            self.assertTrue(all(lane.closed for lane in runtime.envs.lanes))


if __name__=='__main__':unittest.main()
