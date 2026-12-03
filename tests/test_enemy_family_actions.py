"""Offline checks for family boundaries and uncertainty, without memory/game access."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from enemy_family_actions import family_action
import training_dashboard as dashboard


class FamilyActionsTests(unittest.TestCase):
    def test_canine_alias_and_no_universal_zombie_grab(self):
        dog=family_action(2,2,0,1,0x625910)
        self.assertEqual(dog,family_action(0x41,2,0,1,0x625910))
        self.assertIn('UNVERIFIED',dog)
        self.assertNotIn('Grab',dog)
        self.assertIn('code supports target-bound movement',family_action(2,2,2,1,0x625910))
        self.assertNotIn('code supports target-bound movement',family_action(2,2,2,0,0x625910))

    def test_callback_and_table_guards(self):
        for handler in (None,0x6C69D0):
            self.assertIn('Not decoded',family_action(0x20,2,0,0,handler))
        self.assertIn('Changing',family_action(0x20,2,0,0,0x61F210,False))
        self.assertIn('outside checked',family_action(0x20,2,8,0,0x61F210))
        self.assertIn('Not decoded',family_action(5,2,0,0,0x600190))
        self.assertIn('alternate',dashboard.enemy_action(1,2,0,1,handler=0x625910))

    def test_proposals_are_explicit_and_do_not_fabricate_elephant_mapping(self):
        for kind,handler,count in ((2,0x625910,4),(0x41,0x625910,4),(0x21,0x6EA6D0,9)):
            for action in range(count):
                self.assertTrue(family_action(kind,2,action,0,handler).startswith('UNVERIFIED'))
        elephant=family_action(0x20,2,0,0,0x61F210)
        self.assertIn('UNVERIFIED',elephant);self.assertIn('move unmapped',elephant)
        self.assertIn('Trunk sweep',elephant)
        self.assertIn('Not decoded',family_action(0x21,2,9,0,0x6EA6D0))

    def test_lifecycle_does_not_imply_removal_or_death(self):
        label=family_action(2,4,0,1,0x625910)
        self.assertIn('Lifecycle',label)
        self.assertNotIn('removal',label)
        self.assertNotIn('dead',label.lower())

    def test_checked_catalog_bounds_and_lion_aliases(self):
        data=json.loads((ROOT/'derived/enemy_actions.json').read_text())
        self.assertEqual(sum(len(f['entries']) for f in data['checked_families']),87)
        lion=next(f for f in data['checked_families'] if f['handler']=='0x6ea6d0')
        attacks={r['action']:r for r in lion['entries'] if r['category']==2}
        for a,b in ((0,1),(5,6),(7,8)):
            self.assertEqual(attacks[a]['handler'],attacks[b]['handler'])
        for f in data['checked_families']:
            for r in f['entries']:
                self.assertIsNone(r['pose']);self.assertIsNone(r['phase_meanings'])

    def test_behavior_reads_bracket_action_fields(self):
        fields=dashboard.build_fields(item_count=0,enemy_bases=(0x44DE50,))
        names=[f[0] for f in fields]
        self.assertLess(names.index('enemy_0_behavior_handler_start'),names.index('enemy_0_action_category'))
        self.assertGreater(names.index('enemy_0_behavior_handler'),names.index('enemy_0_action_phase'))
        self.assertEqual(next(f[2] for f in fields if f[0]=='enemy_0_behavior_handler'),0x44DEA4)

    def test_zombie_pair_guard_rejects_alternate_callback(self):
        sample={}
        for name,value in (('paired_pointer',0x44DE90),('paired_mode',0xB0)):
            for suffix in ('','_start','_end'):sample[name+suffix]=value
        enemy=dict(type_raw=1,structure='0x0044DE90',base='0x0044DE50',
            action_stable=True,behavior_handler=0x625910,behavior_handler_stable=True)
        label,_=dashboard.zombie_grab(dict(sample=sample,enemies=[enemy]))
        self.assertIn('Unknown',label);self.assertIn('callback',label)
