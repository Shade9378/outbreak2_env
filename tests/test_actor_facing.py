import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from actor_facing import facing


class ActorFacingTests(unittest.TestCase):
    def test_world_axis_quarter_turns(self):
        for raw, degrees, a, b in [(0,0,0,1), (16384,90,1,0),
                                   (-32768,180,0,-1), (-16384,270,-1,0)]:
            value = facing(raw)
            self.assertEqual(value['degrees'],degrees)
            self.assertAlmostEqual(value['direction_a'],a)
            self.assertAlmostEqual(value['direction_b'],b)

    def test_wrap_is_continuous_and_unit_length(self):
        before, after = facing(-1), facing(0)
        self.assertLess(math.hypot(before['direction_a']-after['direction_a'],
                                   before['direction_b']-after['direction_b']),0.0001)
        value=facing(8192)
        self.assertAlmostEqual(math.hypot(value['direction_a'],value['direction_b']),1)

    def test_invalid_or_inactive_data(self):
        for raw in (None,1.5,32768,-32769):
            self.assertIsNone(facing(raw))
        self.assertIsNone(facing(0,False))


if __name__ == '__main__':
    unittest.main()
