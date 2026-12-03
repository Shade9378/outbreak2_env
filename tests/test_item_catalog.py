import copy
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from build_item_catalog import parse
from item_labels import details, offline_names, state, personal_identity, static_placements
from mine_personal_items import mine
import training_dashboard as dashboard


class ItemCatalogTests(unittest.TestCase):
    def test_captured_held_items_with_zero_embedded_entry_resolve(self):

        row=dict(resource_scenario=40,difficulty_start=0,difficulty_raw=0)
        captured=[(0,126,0x1E,38,'Stun Gun'),(4,127,0x19B,27,'Picking Tool'),
                  (5,128,0x19E,30,'I-Shaped Pick'),(6,129,0x19F,31,'S-Shaped Pick'),
                  (7,130,0x1A0,32,'W-Shaped Pick'),(8,131,0x1A1,33,'P-Shaped Pick')]
        for slot,entry,appearance,definition,name in captured:
            row.update({f'inventory_{slot}':entry,f'inventory_{slot}_end':entry})
            prefix=f'item_{entry}_'
            for field,value in [('allocated',1),('entry',0),('appearance',appearance),('behavior',definition)]:
                row[prefix+field]=value;row[prefix+field+'_start']=value
            row.update({prefix+'a':0.,prefix+'b':0.,prefix+'uses':7 if entry==126 else 1,prefix+'collected':1})
        view=dashboard.model(row,{'rooms':{}},dashboard.load_catalog())
        for slot,entry,appearance,definition,name in captured:
            self.assertEqual(view['inventory'][slot]['name'],name)
            self.assertEqual(view['inventory'][slot]['item_id'],f'0x{appearance:04X}')
        self.assertEqual(view['visible_items'],[])
        for changed_key,changed_value in [('inventory_4_end',128),('item_127_allocated',0),
                                         ('item_127_behavior_start',26),('item_127_behavior',26)]:
            changed=dict(row);changed[changed_key]=changed_value
            if changed_key=='item_127_behavior':changed['item_127_behavior_start']=26
            invalid=dashboard.model(changed,{'rooms':{}},dashboard.load_catalog())
            self.assertIsNone(invalid['inventory'][4]['item_id'])
        missing=dict(row);del missing['inventory_4_end']
        self.assertIsNone(dashboard.model(missing,{'rooms':{}},dashboard.load_catalog())['inventory'][4]['item_id'])

    @classmethod
    def setUpClass(cls):
        cls.probes=json.loads((ROOT/'derived/wild_things_item_probes.json').read_text())
        cls.catalog=dashboard.load_catalog()
        cls.data=parse(cls.probes,cls.catalog['appearance'])

    def test_compaction_keeps_distinct_static_and_runtime_ids(self):
        expected={'EASY':125,'NORMAL':118,'HARD':103,'VERY HARD':107}
        for difficulty,count in expected.items():
            rows=self.data['distributions'][difficulty]['rows']
            active=[r for r in rows if not r['absent_candidate']]
            self.assertEqual(len(active),count)
            self.assertEqual([r['predicted_runtime_entry'] for r in active],list(range(1,count+1)))
            self.assertTrue(all(r['predicted_runtime_entry'] is None for r in rows if r['absent_candidate']))
        self.assertTrue(any(r['placement_id']!=r['predicted_runtime_entry']
                            for r in active))
        self.assertEqual(offline_names('EASY')[8],'Bolt Cutter')
        self.assertEqual(offline_names('VERY HARD')[6],'Blue Herb')

    def test_personal_ids_and_character_code_conventions(self):
        data=mine();self.assertEqual(len(data['entries']),16)
        self.assertTrue(all(e['identical_in_020'] for e in data['entries']))
        picks=[e for e in data['entries'] if e['character']=='Alyssa']
        self.assertEqual({e['item_id'] for e in picks},{0x19B,0x19E,0x19F,0x1A0,0x1A1})
        self.assertTrue(all(e['descriptor_character_raw']==6 and e['player_character_raw']==5 for e in picks))
        self.assertTrue(all(e['runtime_entry'] is None and e['current_holder'] is None for e in picks))

    def test_association_not_exclusive_holder_or_other_scenario_claim(self):
        self.assertEqual(personal_identity(0x19E,40,True),('0x019E','Alyssa [prob.]'))
        self.assertEqual(personal_identity(0x19E,10,True),('0x019E',None))
        self.assertEqual(personal_identity(0x1A2,40,True),('0x01A2',None))
        self.assertEqual(personal_identity(0x19E,40,False),(None,None))

    def test_static_candidates_are_room_scoped_and_require_difficulty(self):
        candidates=static_placements('0400300','EASY')
        self.assertTrue(candidates)
        self.assertTrue(all('unverified' in i['status'] for i in candidates))
        self.assertEqual(candidates,static_placements('0400301','EASY'))
        self.assertEqual(static_placements('0400300',None),[])
        self.assertEqual(static_placements('0200100','EASY'),[])

    def test_recipe_relationship_and_unknown_mode(self):
        recipes=self.data['combination_candidates']
        self.assertTrue(any(r['source_item_id']==300 and r['other_item_id']==300
                            and r['result_item_id']==303 for r in recipes))
        self.assertTrue(all(r['mode_meaning'] is None for r in recipes))

    def test_rejects_corrupt_metadata_instead_of_guessing(self):
        probes=copy.deepcopy(self.probes)
        raw=bytearray.fromhex(probes['item04016.tbl']['hex']);raw[4:8]=(174).to_bytes(4,'little')
        probes['item04016.tbl']['hex']=raw.hex()
        with self.assertRaises(ValueError):parse(probes,self.catalog['appearance'])

    def test_semantics_require_matching_scenario_identity(self):
        self.assertIn('Loaded rounds',details(0,45,40,True)['quantity_kind'])
        self.assertEqual(details(0,45,10,True)['category'],'Unknown')
        self.assertEqual(details(0,46,40,True)['category'],'Unknown')
        self.assertEqual(details(0,45,40,False)['category'],'Unknown')
        iron=details(0x67,53,40,True)
        self.assertIn('Durability',iron['quantity_kind'])
        self.assertEqual(iron['capacity'],40)
        self.assertIn('Curved Iron Pipe',iron['change'])

    def test_wider_quantity_field_and_state_guard(self):
        fields={n:(a,f) for n,_,a,f in dashboard.build_fields(item_count=1)}
        self.assertEqual(fields['item_1_uses'],(0x3E1C80,'H'))
        self.assertEqual(fields['item_1_allocated'],(0x3E1C5C,'B'))
        self.assertIn('ownership unresolved',state(dict(valid=True,collected=1)))
        self.assertEqual(state(dict(valid=False,collected=0)),'Invalid / changing')

    def test_runtime_identity_remains_authoritative_and_unstable_item_hidden(self):
        sample=dict(resource_scenario=40,difficulty_start=0,difficulty_raw=0,
            item_1_a=1.,item_1_b=2.,item_1_entry=1,item_1_appearance=0x67,
            item_1_behavior=53,item_1_allocated=1,item_1_uses=300,item_1_collected=0,
            inventory_0=1,equipped=1)
        for name in ('entry','appearance','behavior','allocated'):
            sample['item_1_'+name+'_start']=sample['item_1_'+name]
        view=dashboard.model(sample,{'rooms':{}},self.catalog)
        self.assertEqual(view['items'][0]['name'],'Iron Pipe')
        self.assertEqual(view['inventory'][0]['uses'],300)
        self.assertIn('Equipped',view['inventory'][0]['equipped'])
        sample['item_1_behavior_start']=45
        view=dashboard.model(sample,{'rooms':{}},self.catalog)
        self.assertFalse(view['items'][0]['valid'])
        self.assertIsNone(view['inventory'][0]['uses'])


if __name__=='__main__':unittest.main()
