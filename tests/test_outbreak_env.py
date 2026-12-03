import unittest
from unittest.mock import patch

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.environment.outbreak_env import OutbreakEnv, Snapshot


class FakeBackend:
    observation_shapes = {"player": (2,)}

    def __init__(self):
        self.tick = 0
        self.released = 0
        self.closed = False
        self.sequence = []

    def snapshot(self, **kwargs):
        return Snapshot({"player": np.array([1, 2], dtype=np.float32)}, self.tick, **kwargs)

    def reset(self):
        self.tick = 0
        return self.snapshot()

    def read(self):
        if self.sequence:
            value = self.sequence.pop(0)
            if isinstance(value, Exception):
                raise value
            return value
        self.tick += 1
        return self.snapshot()

    def apply(self, action):
        self.action = action.copy()

    def release(self):
        self.released += 1

    def close(self):
        self.closed = True


class EnvironmentTests(unittest.TestCase):
    def test_advancing_counter_with_unmet_completion_has_distinct_timeout(self):
        backend=FakeBackend();env=OutbreakEnv(backend,reward_mode='zero',step_timeout=.01,poll_interval=0)
        self.addCleanup(env.close);env.reset()
        *_,truncated,info=env.step(np.zeros(9,dtype=np.int64),completion=lambda snapshot:False)
        self.assertTrue(truncated)
        self.assertEqual(info['truncation_reason'],'completion_timeout')
        self.assertGreaterEqual(info['elapsed_updates'],env.updates_per_action)
        self.assertGreater(backend.released,0)
    def setUp(self):
        self.backend = FakeBackend()
        self.env = OutbreakEnv(self.backend, poll_interval=0)
        self.addCleanup(self.env.close)

    def test_gymnasium_contract(self):
        check_env(self.env, skip_render_check=True)

    def test_step_duration_and_sparse_reward(self):
        self.env.reset()
        _, reward, terminal, truncated, info = self.env.step(np.zeros(9, dtype=int))
        self.assertEqual((reward, terminal, truncated), (0, False, False))
        self.assertEqual(info["elapsed_updates"], 4)
        self.assertEqual(info["action_overshoot"], 0)

    def test_copy_observation(self):
        observation, _ = self.env.reset()
        observation["player"][0] = 99
        self.assertEqual(self.env._last.observation["player"][0], 1)

    def test_waits_for_score_and_latches_outcome(self):
        self.env.reset()
        self.backend.sequence = [self.backend.snapshot(success=True, score=999),
                                 self.backend.snapshot(score_ready=True, score=123)]
        _, reward, terminal, truncated, info = self.env.step(np.zeros(9, dtype=int))
        self.assertEqual((reward, terminal, truncated), (123, True, False))
        self.assertTrue(info["success"])
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(9, dtype=int))

    def test_failure_can_have_positive_score(self):
        self.env.reset()
        self.backend.sequence = [self.backend.snapshot(failure=True, score_ready=True, score=80)]
        self.assertEqual(self.env.step(np.zeros(9, dtype=int))[1:4], (80, True, False))

    def test_outcome_reward_is_latched_without_waiting_for_score(self):
        for success in (False,True):
            for origin in ('step','synchronize'):
                with self.subTest(success=success,origin=origin):
                    backend=FakeBackend();env=OutbreakEnv(backend,reward_mode='outcome',poll_interval=0)
                    try:
                        env.reset();backend.sequence=[backend.snapshot(success=success,failure=not success,score=9999,score_ready=False)]
                        result=env.step(np.zeros(9,dtype=int)) if origin=='step' else env.synchronize()
                        self.assertEqual(result[1:4],(1. if success else -1.,True,False))
                        with self.assertRaisesRegex(RuntimeError,'reset'):env.step(np.zeros(9,dtype=int))
                    finally:env.close()

    def test_backward_counter_releases_input(self):
        self.env.reset()
        self.backend.tick = -1
        self.backend.sequence = [self.backend.snapshot()]
        count = self.backend.released
        with self.assertRaisesRegex(RuntimeError, "backwards"):
            self.env.step(np.zeros(9, dtype=int))
        self.assertGreater(self.backend.released, count)

    def test_read_exception_releases_input(self):
        self.env.reset()
        self.backend.sequence = [ConnectionError("disconnect")]
        count = self.backend.released
        with self.assertRaises(ConnectionError):
            self.env.step(np.zeros(9, dtype=int))
        self.assertGreater(self.backend.released, count)

    def test_stall_truncates(self):
        self.env.reset()
        self.backend.sequence = [self.backend.snapshot()]
        with patch("src.environment.outbreak_env.time.monotonic", side_effect=[0, 6]):
            result = self.env.step(np.zeros(9, dtype=int))
        self.assertTrue(result[3])
        self.assertEqual(result[4]["truncation_reason"], "counter_timeout")

    def test_missing_score_is_not_paid(self):
        self.env.reset()
        self.backend.sequence = [self.backend.snapshot(success=True, score=999)]
        with patch("src.environment.outbreak_env.time.monotonic", side_effect=[0, 0, 31]):
            with self.assertRaisesRegex(RuntimeError, "reward withheld"):
                self.env.step(np.zeros(9, dtype=int))

    def test_horizon_truncates_and_requires_reset(self):
        self.env.max_steps = 1
        self.env.reset()
        self.assertTrue(self.env.step(np.zeros(9, dtype=int))[3])
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(9, dtype=int))

    def test_bad_action_and_no_reset(self):
        with self.assertRaises(RuntimeError):
            self.env.step(np.zeros(9, dtype=int))
        self.env.reset()
        with self.assertRaises(ValueError):
            self.env.step([5] + [0] * 8)

    def test_conflicting_outcomes_rejected(self):
        self.env.reset()
        self.backend.sequence = [self.backend.snapshot(success=True, failure=True)]
        with self.assertRaisesRegex(RuntimeError, "Conflicting"):
            self.env.step(np.zeros(9, dtype=int))

    def test_close_is_idempotent(self):
        self.env.close()
        self.env.close()
        self.assertTrue(self.backend.closed)
        with self.assertRaises(RuntimeError):
            self.env.reset()


if __name__ == "__main__":
    unittest.main()
