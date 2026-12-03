"""Region parser regressions for full Wild Things extraction."""
import struct
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from add_near_zoo_transitions import parse_regions


class RegionTests(unittest.TestCase):
    def test_degenerate_nontransition_is_retained_not_invented(self):
        words=[0]*44;words[0]=11
        table=struct.pack('<3I',1,1,12)+struct.pack('<44i',*words)
        with self.assertRaises(ValueError):parse_regions(table,0,set())
        rows=parse_regions(table,0,set(),allow_degenerate_nontransitions=True)
        self.assertIn('degenerate',rows[0]['spatial_status'])
        self.assertNotIn('candidate_target_room',rows[0])
        words[0]=0
        table=struct.pack('<3I',1,1,12)+struct.pack('<44i',*words)
        with self.assertRaises(ValueError):parse_regions(table,0,set(),allow_degenerate_nontransitions=True)
