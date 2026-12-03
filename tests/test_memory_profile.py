import unittest
from tools.summarize_memory_profile import trend,MIB


class MemoryTrendTests(unittest.TestCase):
    def test_fixed_footprint_after_warmup_is_bounded(self):
        result=trend([(i*60000,1024*MIB) for i in range(5)])
        self.assertEqual(result['assessment'],'bounded_in_observed_window')
        self.assertEqual(result['linear_slope_mib_per_minute'],0)

    def test_large_linear_growth_is_flagged(self):
        result=trend([(i*60000,(1024+64*i)*MIB) for i in range(5)])
        self.assertEqual(result['assessment'],'growth_or_change_requires_review')
        self.assertAlmostEqual(result['linear_slope_mib_per_minute'],64)

    def test_short_window_does_not_establish_plateau(self):
        result=trend([(0,1024*MIB),(30000,1024*MIB)])
        self.assertEqual(result['assessment'],'insufficient_window')
