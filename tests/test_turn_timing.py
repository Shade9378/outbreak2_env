"""Turn-duration ablation preserves the other action recipes."""
import unittest
from src.environment.semantic_actions import catalog


class TurnTimingTests(unittest.TestCase):
    def test_only_two_turn_recipes_change(self):
        baseline=catalog({'forward':12})
        longer=catalog({'forward':12,'turn':8})
        changed=[]
        for a,b in zip(baseline['actions'],longer['actions']):
            if a!=b:
                changed.append(a['name'])
                self.assertEqual(a['phases'][0]['updates'],4)
                self.assertEqual(b['phases'][0]['updates'],8)
        self.assertEqual(changed,['turn_left','turn_right'])
        self.assertNotEqual(baseline['sha256'],longer['sha256'])

    def test_default_turn_follows_move(self):
        actions=catalog({'move':6})['actions']
        self.assertEqual(actions[3]['phases'][0]['updates'],6)
        for value in (0,121,True,2.5):
            with self.assertRaises(ValueError):catalog({'turn':value})


if __name__=='__main__':unittest.main()
