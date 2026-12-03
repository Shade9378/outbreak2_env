"""Pure decoder verification; no emulator connection."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from probe_player_status import decode,FIELDS


class DecoderTests(unittest.TestCase):
    def test_little_endian_bytes_and_independent_masks(self):
        row=decode(0x0482840A)
        self.assertEqual(row['bytes_from_word'],[0x0A,0x84,0x82,0x04])
        bits=row['candidate_bits']
        self.assertTrue(bits['bleeding_candidate'])
        self.assertTrue(bits['downed_candidate'])
        self.assertTrue(bits['contact_candidate'])
        self.assertFalse(bits['contact_immunity_candidate'])
        self.assertTrue(bits['grab_contact_candidate'])
        self.assertTrue(bits['motion_active_candidate'])
        self.assertTrue(bits['grab_forced_action_candidate'])
        self.assertTrue(all(op in (0,1,2) for _,op,_,_ in FIELDS))
    def test_zero_and_unsigned_range(self):
        self.assertFalse(any(decode(0)['candidate_bits'].values()))
        for value in (-1,0x100000000):
            with self.assertRaises(ValueError):decode(value)


if __name__=='__main__':unittest.main()
