import unittest
from tools.continue_notebook_sampler import progress


class NotebookContinuationTests(unittest.TestCase):
    def test_zero_pickups_stop_after_two_flat_windows(self):
        rows=[dict(episodes=10,successes=0)]*3
        history,stop=progress(rows)
        self.assertTrue(stop);self.assertEqual(history[-1]['flat_windows'],2)
        self.assertFalse(progress(rows[:2])[1])

    def test_new_pickup_rate_restarts_patience(self):
        rows=[dict(episodes=10,successes=n) for n in (0,0,1,1)]
        history,stop=progress(rows)
        self.assertFalse(stop);self.assertEqual(history[-1]['flat_windows'],1)
        self.assertTrue(progress(rows+[dict(episodes=10,successes=1)])[1])


if __name__=='__main__':unittest.main()
