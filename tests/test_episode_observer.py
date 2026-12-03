import unittest

from tests.test_episode_signals import result
from tools.observe_episode_verification import OutcomeTracker


def gameplay(tick=10):
    values=result(0,0)
    values.update(tick=tick,allocated=1,allocated_guard=1,episode_stage=2,episode_stage_start=2)
    return values


def ending(failure=0,clear=1,tick=20,score=100):
    values=result(failure,clear);values.update(tick=tick,episode_result_score=score)
    return values


class EpisodeObserverTests(unittest.TestCase):
    def test_preexisting_result_is_not_a_fresh_clear(self):
        tracker=OutcomeTracker()
        self.assertIsNone(tracker.update(ending()))
        self.assertFalse(tracker.armed)

    def test_fresh_clear_requires_guarded_ready_result(self):
        tracker=OutcomeTracker();self.assertIsNone(tracker.update(gameplay()))
        values=ending();values['episode_result_state_guard']=0
        self.assertIsNone(tracker.update(values))
        self.assertEqual(tracker.update(ending())['outcome'],'success')

    def test_natural_failure_metadata_retains_nonzero_score(self):
        tracker=OutcomeTracker();tracker.update(gameplay())
        event=tracker.update(ending(1,0,score=8))
        self.assertEqual(event['outcome'],'failure');self.assertEqual(event['score'],8)

    def test_counter_reset_conflict_and_invalid_tick_cannot_certify_outcome(self):
        tracker=OutcomeTracker();tracker.update(gameplay(100))
        self.assertIsNone(tracker.update(ending(tick=1)))
        tracker.update(gameplay(10));self.assertIsNone(tracker.update(ending(1,1)))
        self.assertIsNone(tracker.update(gameplay(float('nan'))));self.assertFalse(tracker.armed)
