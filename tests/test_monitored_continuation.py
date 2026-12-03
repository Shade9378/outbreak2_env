"""Plateau decisions are sustained and resumed weights/Adam stay intact."""
import hashlib
import tempfile
from pathlib import Path
import unittest
from tools.continue_v4_monitored import ProgressMonitor,MonitoredRuntime
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime


def episodes(distances,goal=False):
    return [dict(task_best_distance=value,task_success=goal,player_health=2000) for value in distances]


class MonitoredContinuationTests(unittest.TestCase):
    def test_native_boundary_has_no_optimizer_gap_transition(self):
        from types import SimpleNamespace
        runtime=Runtime.__new__(Runtime);runtime.check_stop=lambda:None
        runtime.env_factories=None
        runtime.initial_updates=0;runtime.transition_discounts=[];runtime.transition_lambda_powers=[]
        runtime.envs=SimpleNamespace(env=SimpleNamespace(interface={'interaction_clock':'native_poll_gate_v1'}))
        observation=object();done=object()
        actual=runtime.before_rollout(None,observation,done,2,None)
        self.assertIs(actual[0],observation);self.assertIs(actual[1],done)

    def test_flat_curve_waits_for_two_full_windows_after_baseline(self):
        monitor=ProgressMonitor()
        self.assertIsNone(monitor.observe(episodes([2000]*10)))
        self.assertIsNone(monitor.observe(episodes([2000]*20)))
        self.assertEqual(monitor.observe(episodes([2000]*30)),'no_measured_navigation_progress')

    def test_progress_resets_patience_and_goal_windows_keep_running(self):
        monitor=ProgressMonitor()
        self.assertIsNone(monitor.observe(episodes([2500]*10)))
        self.assertIsNone(monitor.observe(episodes([2500]*10+[2000]*10)))
        self.assertEqual(monitor.flat_windows,0)
        self.assertIsNone(monitor.observe(episodes([2500]*10+[2000]*20)))
        self.assertIsNone(monitor.observe(episodes([2500]*10+[2000]*20)+episodes([100]*10,True)))
        self.assertEqual(monitor.flat_windows,0)

    def test_budget_limit_is_distinct_from_a_plateau(self):
        monitor=ProgressMonitor()
        self.assertEqual(monitor.observe(episodes([2000]*50)),'episode_target')

    def test_missing_distance_is_not_classified_as_learning_failure(self):
        with self.assertRaisesRegex(ValueError,'Missing navigation'):
            ProgressMonitor().observe(episodes([None]*10))

    def test_actual_pinned_resume_verifies_model_and_adam(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);factory=make_factory(dict(action_mode='tank'),synthetic=True)
            options=dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1)
            Runtime(factory,root/'source',options,device='cpu',synthetic=True).run()
            source=root/'source/last.pt';digest=hashlib.sha256(source.read_bytes()).hexdigest()
            runtime=MonitoredRuntime(factory,root/'resumed',options,device='cpu',synthetic=True,
                resume=source,actor_source=None)
            runtime.monitor=ProgressMonitor()
            result=runtime.run()
            self.assertTrue(runtime.restore_verified)
            self.assertEqual(result['steps_this_run'],8)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),digest)


if __name__=='__main__':unittest.main()
