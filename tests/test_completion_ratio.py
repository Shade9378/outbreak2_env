import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from mine_completion_ratio import game_completion_ratio, mine


class CompletionRatioTests(unittest.TestCase):
    def test_counts_both_words_and_truncates(self):
        self.assertEqual(game_completion_ratio(1, 1, 51), 3)
        self.assertEqual(game_completion_ratio(0xffffffff, (1 << 19)-1, 51), 100)

    def test_game_does_not_clamp_invalid_bits_to_100(self):
        self.assertEqual(game_completion_ratio(0xffffffff, 0xffffffff, 51), 125)

    def test_zero_denominator_is_game_fallback(self):
        self.assertEqual(game_completion_ratio(0, 0, 0), 100)

    def test_input_widths(self):
        with self.assertRaises(ValueError):
            game_completion_ratio(-1, 0, 51)

    def test_wild_things_deduplicates_alternative_conditions(self):
        result = mine()
        wild = result['tables'][result['scenario_lookup_u8'][40]]
        self.assertEqual([len(g['records']) for g in wild['groups']], [62, 4])
        self.assertEqual(wild['unique_event_ids'], list(range(51)))
        self.assertEqual(wild['denominator'], 51)


if __name__ == '__main__':
    unittest.main()
