"""Diagnostic termination and critic controls preserve live safety contracts."""

from types import SimpleNamespace
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

from tools.probe_live_navigation import OneDecisionEnv
from tools.diagnose_navigation_credit import CreditDiagnosticRuntime
from tools.cleanrl_runtime import upstream_module


class DiagnosticEnv(gym.Env):
    action_space = spaces.Discrete(5)
    observation_space = spaces.Box(-1., 1., (28,), np.float32)
    interface = dict(encoder='legacy')

    def step(self, action):
        return np.zeros(28, np.float32), -.01, False, False, dict(
            task_success=False, diagnostics=dict(player_health=2000))


class NavigationDiagnosticTests(unittest.TestCase):
    def test_invalid_kl_threshold_is_rejected_before_private_emulator_launch(self):
        from tools.train_session import main
        with patch.object(sys, 'argv', ['train_session', '--output', 'unused', '--target-kl', '0']), \
                patch('tools.train_session.Path.read_text', return_value='{}'), \
                patch('tools.train_session.start_instance') as launch:
            with self.assertRaises(SystemExit):
                main()
            launch.assert_not_called()

    def test_single_decision_terminal_is_diagnostic_not_task_success(self):
        env = OneDecisionEnv(DiagnosticEnv())
        _, reward, term, trunc, info = env.step(0)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertFalse(info['task_success'])
        self.assertTrue(info['diagnostic_terminal'])
        self.assertEqual(reward, -.01)

    def test_diagnostic_does_not_hide_live_faults_or_damage(self):
        env = OneDecisionEnv(DiagnosticEnv())
        env.env.step = lambda action: (_ for _ in ()).throw(RuntimeError('clock rollback'))
        with self.assertRaisesRegex(RuntimeError, 'clock rollback'):
            env.step(0)
        env.env.step = lambda action: (None, 0., False, False,
                                      dict(diagnostics=dict(player_health=1900)))
        with self.assertRaisesRegex(RuntimeError, 'health guard'):
            env.step(0)

    def test_zero_critic_control_preserves_exact_actor_initialization(self):
        boundary = SimpleNamespace(single_observation_space=DiagnosticEnv.observation_space,
                                   single_action_space=DiagnosticEnv.action_space)
        agents = []
        for mode in ('stock', 'zero'):
            runtime = CreditDiagnosticRuntime.__new__(CreditDiagnosticRuntime)
            runtime.run_config = dict(critic_initialization=mode)
            torch.manual_seed(1)
            agents.append(runtime.agent(upstream_module().Agent, boundary))
        for before, after in zip(agents[0].actor.parameters(), agents[1].actor.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        observation = torch.randn(10, 28)
        torch.testing.assert_close(agents[1].get_value(observation), torch.zeros(10, 1))
        self.assertGreater(float(agents[0].get_value(observation).abs().sum().detach()), 0.)

    def test_zero_baseline_counterfactual_removes_value_bootstrap_adjustment(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = CreditDiagnosticRuntime.__new__(CreditDiagnosticRuntime)
            runtime.args = SimpleNamespace(gae_lambda=.97)
            runtime.transition_discounts = [.9]
            runtime.transition_lambda_powers = [1.]
            runtime.raw_rewards = [.1]
            runtime.output = Path(directory)
            runtime.updates = 0
            runtime.namespace = dict(actions=torch.zeros(1, 1), obs=torch.zeros(1, 1, 28))
            advantages, _ = runtime.advantages(torch.tensor([[.5]]), torch.tensor([[.2]]),
                torch.zeros(1, 1), torch.tensor([[.3]]), torch.zeros(1))
            self.assertAlmostEqual(float(advantages.item()), .57, places=6)
            with np.load(runtime.output / 'rollout_001.npz') as data:
                self.assertAlmostEqual(float(data['zero_baseline_advantages'].item()), .1, places=6)


if __name__ == '__main__':
    unittest.main()
