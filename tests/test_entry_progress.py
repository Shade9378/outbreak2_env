"""Entry monitor rejects proximity-only progress and allows measured entry gains."""
import unittest
from tools.entry_progress import EntryProgressMonitor


def window(count,seconds=100):
    return [dict(task_success=i<count,task_best_distance=0,game_counter=seconds*30,
        episode_start_counter=0) for i in range(10)]


class EntryProgressTests(unittest.TestCase):
    def test_proximity_without_entry_stops_at_twenty(self):
        monitor=EntryProgressMonitor()
        self.assertIsNone(monitor.observe(window(0)))
        self.assertEqual(monitor.observe(window(0)*2),'no_actual_entries_after_20')
    def test_two_flat_windows_stop(self):
        monitor=EntryProgressMonitor();self.assertIsNone(monitor.observe(window(2)*2))
        self.assertEqual(monitor.observe(window(2)*3),'no_entry_improvement')
    def test_faster_entries_reset_patience(self):
        monitor=EntryProgressMonitor();rows=window(2)*2+window(2,75)
        self.assertIsNone(monitor.observe(rows));self.assertEqual(monitor.flat,0)
        self.assertEqual(monitor.observe(rows+window(2,75)*2),'episode_target')


if __name__=='__main__':unittest.main()
