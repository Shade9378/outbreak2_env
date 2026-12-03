"""Dashboard contract checks using fake memory; no emulator interaction."""
import argparse
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import training_dashboard as dashboard


def room(x=0):
    return {'geometry': {
        'ground_candidate': {'triangles': [{'vertices': [[x,0,0],[x+100,0,0],[x,0,100]]}]},
        'wall_candidate': {'triangles': [{'vertices': [[x,0,0],[x,10,0],[x,0,100]]}]}}}


def sample():
    return dict(position_a=10., position_b=10., health=100, virus=100800,
        difficulty_start=0,difficulty_raw=0,
        resource_scenario=40,resource_room=1,resource_variant=0,
        resource_scenario_start=40,resource_room_start=1,resource_variant_start=0,
        character=5, character_start=5, character_end=5, status_0=2, status_1=16, status_2=128, status_3=0,
        equipped=1, inventory_0=1, inventory_4=2,
        item_1_entry=1, item_1_appearance=0x012c, item_1_a=20., item_1_b=20.,
        item_1_collected=0, item_1_uses=1, item_1_behavior=45,
        enemy_0_a=30., enemy_0_b=30., enemy_0_type=1, enemy_0_health=1020,
        enemy_0_allocated_start=1,enemy_0_allocated=1,enemy_0_update_gate=1,enemy_0_pool_id=0,
        enemy_0_flags=23,enemy_0_animation_selector=0x2050,enemy_0_animation_clip=16,
        enemy_0_action_category=1,enemy_0_action_category_start=1,
        enemy_0_action_id=4,enemy_0_action_id_start=4,
        enemy_0_action_phase=1,enemy_0_action_phase_start=1,
        enemy_0_paired_pointer=0,enemy_0_paired_pointer_start=0,
        paired_pointer=0,paired_pointer_start=0,paired_pointer_end=0,
        paired_mode=0,paired_mode_start=0,paired_mode_end=0,
        events_0=2, events_1=2, tick=10., tick_start=10.,
        condition_variant=0,action_category=17,action_id=0,action_phase=1,
        animation_clip=511,animation_clip_secondary=511,animation_selector=0x2050)


class DashboardDataTests(unittest.TestCase):
    def test_facing_offsets_and_allocation_identity_guards(self):
        fields={n:(a,f) for n,_,a,f in dashboard.build_fields(player=2,item_count=0,enemy_bases=[0x44DE50])}
        self.assertEqual(fields['heading'],(0x4C6FA2,'h'))
        self.assertEqual(fields['enemy_0_heading'],(0x44DF22,'h'))
        self.assertNotIn('rotation',fields)
        row=sample()
        row.update(heading=16384,player_allocated=1,player_allocated_start=1,
                   enemy_0_heading=-16384,enemy_0_type_start=1,enemy_0_variant=0,enemy_0_variant_start=0)
        view=self.view(row)
        self.assertEqual(view['player_facing']['degrees'],90)
        self.assertEqual(view['enemies'][0]['facing']['degrees'],270)
        self.assertIn('90.0',dict((r[0],r[1]) for r in dashboard.player_rows(view))['Facing yaw'])
        row['player_allocated_start']=0
        row['enemy_0_variant_start']=1
        view=self.view(row)
        self.assertIsNone(view['player_facing'])
        self.assertIsNone(view['enemies'][0]['facing'])

    def test_completion_monitor_uses_live_denominator_and_unknown_guards(self):
        fields={n:(a,f) for n,_,a,f in dashboard.build_fields(item_count=0,enemy_bases=[])}
        self.assertEqual(fields['completion_event_count'],(0x3D4F04,'B'))
        self.assertTrue(dashboard.completion_monitor(dict(events_0=1,events_1=1,
            completion_event_count=51)).startswith('Completion: 3% (2/51'))
        self.assertTrue(dashboard.completion_monitor(dict(events_0=1,events_1=1,
            completion_event_count=30)).startswith('Completion: 6% (2/30'))
        for count in (None,0,65):
            self.assertIn('Unknown',dashboard.completion_monitor(dict(events_0=0,
                events_1=0,completion_event_count=count)))
        self.assertIn('Unknown',dashboard.completion_monitor(dict(events_0=None,
            events_1=0,completion_event_count=51)))
        self.assertIn('inconsistent',dashboard.completion_monitor(dict(events_0=0xffffffff,
            events_1=0xffffffff,completion_event_count=51)))

    def test_aim_direction_uses_corrected_observation_and_preserves_guards(self):
        fields={n:(a,f) for n,_,a,f in dashboard.build_fields(player=2,item_count=0,enemy_bases=[])}
        self.assertEqual(fields['aim_angle'],(0x4C7AF0,'h'))
        self.assertEqual(fields['aim_band'],(0x4C7AF5,'B'))
        row={n:v for n,v in [('player_allocated',1),('action_category',2),('action_id',1),
                             ('action_phase',13),('aim_angle',-6000),('aim_band',2)]}
        row.update({n+'_start':v for n,v in list(row.items())})
        self.assertEqual(dashboard.aim_candidate(row),'Looking down [obs]; angle -6000; band 2')
        row.update(aim_angle=6000,aim_angle_start=6000,aim_band=0,aim_band_start=0)
        self.assertEqual(dashboard.aim_candidate(row),'Looking up [obs]; angle 6000; band 0')
        row.update(aim_angle=0,aim_angle_start=0,aim_band=1,aim_band_start=1)
        self.assertEqual(dashboard.aim_candidate(row),'Level [prob.]; angle 0; band 1')
        row.update(aim_angle=-6000,aim_angle_start=-6000,aim_band=2,aim_band_start=2)
        row['aim_band_start']=1
        self.assertIn('changing',dashboard.aim_candidate(row))
        row.update(aim_band_start=2,action_category=1,action_category_start=1)
        self.assertEqual(dashboard.aim_candidate(row),'Not aiming')
        inactive=dict(row,player_allocated=0,player_allocated_start=0)
        self.assertIn('inactive',dashboard.aim_candidate(inactive))
        outside={k:v for k,v in row.items() if not k.startswith('aim_')}
        self.assertEqual(dashboard.aim_candidate(outside),'Not aiming')
        outside['action_category_start']=2
        self.assertIn('changing',dashboard.aim_candidate(outside))
        row.update(action_category=2,action_category_start=2,aim_band=7,aim_band_start=7)
        self.assertIn('unrecognized',dashboard.aim_candidate(row))
        self.assertIn('unavailable',dashboard.aim_candidate({}))

    def test_candidate_height_addresses_and_unknown_guards(self):
        fields={n:(a,f) for n,_,a,f in dashboard.build_fields(player=2,item_count=0,enemy_bases=[0x477D00])}
        self.assertEqual(fields['position_height'],(0x4C5E4C+0x1100,'f'))
        self.assertEqual(fields['enemy_0_height'],(0x477D7C,'f'))
        row=sample();row.update(position_height=100.,enemy_0_height=250.,
                                player_allocated=1,player_allocated_start=1)
        view=self.view(row)
        self.assertEqual(view['player_height'],100.)
        self.assertEqual(view['enemies'][0]['height'],250.)
        self.assertNotIn('height_delta',view['enemies'][0])
        self.assertIn('PROBABLE',view['height_status'])
        for value in (None,float('nan'),float('inf')):
            row['position_height']=value
            self.assertIsNone(self.view(row)['player_height'])
        row.update(position_height=0.,enemy_0_height=0.)
        self.assertEqual(self.view(row)['player_height'],0.)
        self.assertEqual(self.view(row)['enemies'][0]['height'],0.)
        row['enemy_0_height']=float('nan')
        self.assertIsNone(self.view(row)['enemies'][0]['height'])
        row.update(enemy_0_height=10.,player_allocated_start=0)
        self.assertIsNone(self.view(row)['player_height'])
        self.assertEqual(self.view(row)['enemies'][0]['height'],10.)

    def test_mined_identity_does_not_confuse_type_variant_or_behavior(self):
        row=sample();row.update(enemy_0_variant=31,enemy_0_variant_start=31,enemy_0_type_start=1)
        enemy=self.view(row)['enemies'][0]
        self.assertIn('plant zombie',enemy['type'])
        self.assertEqual(enemy['model_name'],'E01_31')
        self.assertIn('Pursuing',enemy['action'])
        row['enemy_0_variant_start']=32
        self.assertEqual(self.view(row)['enemies'][0]['type'],'Human zombie')
        for kind,name in ((0x20,'Elephant'),(0x41,'Hyena')):
            row.update(enemy_0_type=kind,enemy_0_type_start=kind,
                       enemy_0_variant=0,enemy_0_variant_start=0)
            enemy=self.view(row)['enemies'][0]
            self.assertIn(name,enemy['type'])
            self.assertIn('Not decoded',enemy['action'])

    def test_audited_dispatch_guards_and_unverified_pose_labels(self):
        for category,action in ((1,2),(2,4),(5,15)):
            self.assertIn('No-op',dashboard.enemy_action(1,category,action,1))
        for category,action in ((2,13),(4,15),(7,6),(10,5)):
            label=dashboard.enemy_action(1,category,action,1)
            self.assertIn('Empty dispatch',label)
            self.assertNotIn('Attacking',label)
        for category in (6,8,9,11):
            self.assertIn('pose unresolved',dashboard.enemy_action(1,category,99,1))
        self.assertEqual(dashboard.enemy_action(1,1,21,1),dashboard.enemy_action(1,1,0,1))
        self.assertEqual(dashboard.enemy_action(1,5,42,1),dashboard.enemy_action(1,5,31,1))
        self.assertIn('Alternate behavior',dashboard.enemy_action(1,10,0,1))
        self.assertIn('pose unverified',dashboard.enemy_action(1,2,3,1))
        self.assertIn('probable',dashboard.enemy_action(1,4,0,1))
        self.assertEqual(dashboard.enemy_action(1,4,0,1,False),'Changing / unavailable')
        self.assertIn('Not decoded',dashboard.enemy_action(0x20,4,0,1))

    def test_door_color_precedence_and_unknowns(self):
        cases=[('Closed','Locked','Locked'),('Closed','Unlocked','Unlocked'),
               ('Open','Locked','Open'),('Open','Unlocked','Open'),
               ('Transition','Unlocked','Transition'),('Unknown','Unlocked','Unknown'),
               ('Closed','Unknown','Unknown')]
        for state,lock,key in cases:
            with self.subTest(state=state,lock=lock):
                self.assertEqual(dashboard.door_color(dict(state=state,lock=lock)),dashboard.DOOR_COLORS[key])

    def setUp(self):
        self.catalog = dashboard.load_catalog()
        self.scenario = {'rooms': {'0400100': room(), '0400200': room(200)}}

    def view(self, row=None, **kwargs):
        return dashboard.model(row or sample(), self.scenario, self.catalog, **kwargs)

    def test_cheat_tables_and_bit_order(self):
        self.assertEqual(len(self.catalog['events']), 51)
        self.assertEqual(self.catalog['events'][1], (0, 2, 'Cut chain on zoo gate'))
        self.assertIn('Bolt Cutter', self.catalog['inventory']['Item Digits - Wild Things (EASY)'][8])
        self.assertEqual(self.catalog['appearance'][0x012c], 'Green Herb')
        self.assertEqual(max(self.catalog['inventory']['Item Digits - Wild Things (HARD)']), 103)

    def test_only_current_room_and_pickup_drop(self):
        row = sample()
        self.assertEqual(self.view(row)['room'], '0400100')
        self.assertEqual(len(self.view(row)['visible_items']), 1)
        row['item_1_collected'] = 1
        self.assertEqual(self.view(row)['visible_items'], [])
        self.assertEqual(self.view(row)['inventory'][0]['name'], 'Green Herb')
        row['item_1_collected'] = 0
        self.assertEqual(len(self.view(row)['visible_items']), 1)
        row['item_1_a'] = 250.
        self.assertEqual(self.view(row)['visible_items'], [])
        row['item_1_a'] = 20.; row['item_1_collected'] = 7
        self.assertEqual(self.view(row)['visible_items'], [])

    def test_overlap_is_resolved_by_live_room_not_position(self):
        self.scenario['rooms']['0400200'] = room()
        self.assertEqual(self.view()['room'], '0400100')
        row=sample();row['resource_room']=row['resource_room_start']=2
        self.assertEqual(self.view(row)['room'], '0400200')
        self.assertIn('AUTO', self.view(row)['room_status'])

    def test_unmapped_room_and_invalid_position(self):
        row = sample(); row['position_a'] = float('nan')
        self.assertEqual(self.view(row)['room'], '0400100')
        row['resource_room']=row['resource_room_start']=12
        self.assertIsNone(self.view(row)['room'])
        self.assertEqual(self.view(row)['runtime_room'], '0401200')

    def test_transition_sample_and_invalid_selector_rejected(self):
        row=sample();row['resource_room_start']=2
        self.assertIsNone(self.view(row)['room'])
        row=sample();row['resource_scenario']=row['resource_scenario_start']=65535
        self.assertIsNone(dashboard.resource_id(row))
        row=sample();row['resource_variant']=row['resource_variant_start']=1
        self.assertEqual(dashboard.resource_id(row),'0400101')

    def test_status_virus_and_objectives(self):
        view = self.view()
        self.assertEqual(view['virus_percentage'], 50)
        self.assertEqual(view['status'], ['Bleeding', 'Enemy-contact immunity', 'Motion active'])
        self.assertIn('Cut chain on zoo gate', view['events'])
        self.assertIn('Used elephant key', view['events'])
        row = sample(); row['character'] = 0
        self.assertIsNone(self.view(row)['virus_percentage'])

    def test_virus_character_switching_and_explicit_override(self):
        expected=(151200,273600,100800,345600,345600,201600,345600,100800)
        fields={n:(a,f) for n,_,a,f in dashboard.build_fields(player=3,item_count=0,enemy_bases=[])}
        self.assertEqual(fields['character_end'],(0x4C8BC0,'B'))
        for character,maximum in enumerate(expected):
            row=sample();row.update(character=character,character_start=character,
                                    character_end=character,virus=maximum//2)
            view=self.view(row)
            self.assertEqual(view['virus_percentage'],50.)
            self.assertEqual(view['virus_maximum'],maximum)
            self.assertIn('BIN/2.dat',view['virus_maximum_source'])
            row['virus']=maximum
            self.assertEqual(self.view(row)['virus_percentage'],100.)
        row=sample();row.update(character=8,character_start=8,character_end=8)
        self.assertIsNone(self.view(row)['virus_percentage'])
        self.assertEqual(self.view(row,virus_max=100800)['virus_percentage'],100.)
        for field in ('character_start','character_end'):
            row=sample();row[field]=0
            self.assertIsNone(self.view(row)['virus_percentage'])
        for invalid in (None,float('nan'),float('inf'),-1):
            row=sample();row['virus']=invalid
            self.assertIsNone(self.view(row)['virus_percentage'])

    def test_player_status_flags_are_independent_and_match_notes(self):
        expected=[(0,2,'Bleeding'),(0,8,'Downed'),(1,4,'Contact'),
                  (1,16,'Enemy-contact immunity'),(1,128,'Target-selection exclusion'),
                  (2,2,'Normal/control base'),(2,128,'Motion active'),
                  (3,4,'Interaction cancellation')]
        self.assertEqual(list(dashboard.STATUS_BITS),expected)
        for byte,mask,label in expected:
            row=sample();row.update({f'status_{i}':0 for i in range(4)})
            row[f'status_{byte}']=mask
            self.assertEqual(self.view(row)['status'],[label])
        row=sample();row.update(status_0=0,status_1=0x84,status_2=0,status_3=4,
                               enemy_0_animation=36)
        self.assertEqual(self.view(row)['status'],
                         ['Contact','Target-selection exclusion','Interaction cancellation'])

        row.update(status_1=0,status_3=0)
        self.assertEqual(self.view(row)['status'],[])

    def test_action_and_motion_are_independent(self):
        previous = sample(); row = sample(); row['enemy_0_a'] += 10
        view = self.view(row, previous=previous, dt=1)
        self.assertEqual(view['enemies'][0]['movement'], 'moving')
        self.assertIn('Pursuing target',view['enemies'][0]['action'])
        self.assertEqual(dashboard.enemy_action(1,1,99,1), 'Not decoded')
        self.assertIn('Not decoded',dashboard.enemy_action(0x41,1,4,1))

    def test_flags_36_do_not_establish_grab_or_animation(self):
        row=sample();row.update(enemy_0_flags=36,enemy_0_target_pointer=0x4C5E10)
        self.assertIn('Pursuing',self.view(row)['enemies'][0]['action'])
        self.assertEqual(dashboard.zombie_grab(self.view(row))[0],'No')
        self.assertEqual(self.view(row)['enemies'][0]['animation_clip'],16)

    def test_high_level_player_rows_do_not_guess_actions(self):
        row=sample();row.update(status_1=0x80,status_3=4,animation_clip=100,
                               _monotonic=2.)
        rows={name:(value,source)for name,value,source in dashboard.player_rows(self.view(row),2)}
        self.assertIn('Not decoded',rows['Current action'][0])
        self.assertEqual(rows['Health'][1],'0x004C7450')
        self.assertEqual(rows['Grabbed by zombie'][0],'No')
        self.assertNotIn('Movement',rows)
        previous=dict(row,_monotonic=1.,position_a=0.)
        rows={name:value for name,value,_ in dashboard.player_rows(self.view(row),previous=previous)}
        self.assertNotIn('Movement',rows)
        row.pop('status_0')
        rows={name:value for name,value,_ in dashboard.player_rows(self.view(row))}
        self.assertEqual(rows['Bleeding'],'Unknown')

    def test_grab_requires_reciprocal_pair_mode_action_and_stable_reads(self):
        row=sample()
        for suffix in ('','_start','_end'):
            row['paired_pointer'+suffix]=0x44DE90
            row['paired_mode'+suffix]=0xB0
        for suffix in ('','_start'):
            row['enemy_0_paired_pointer'+suffix]=0x4C5E10
            row['enemy_0_action_category'+suffix]=2
            row['enemy_0_action_id'+suffix]=0
            row['enemy_0_action_phase'+suffix]=3
        value,source=dashboard.zombie_grab(self.view(row))
        self.assertTrue(value.startswith('Yes'))
        self.assertIn('0x004C694C',source)
        self.assertIn('0x0044E9CC',source)
        self.assertIn('Unknown',dashboard.zombie_grab(self.view(row),2)[0])
        row['enemy_0_paired_pointer']=row['enemy_0_paired_pointer_start']=0x4C6F10
        self.assertTrue(dashboard.zombie_grab(self.view(row),2)[0].startswith('Yes'))
        row['enemy_0_action_phase']=row['enemy_0_action_phase_start']=6
        self.assertIn('Release',dashboard.zombie_grab(self.view(row),2)[0])
        row['enemy_0_action_id']=row['enemy_0_action_id_start']=6
        self.assertIn('Unknown',dashboard.zombie_grab(self.view(row),2)[0])
        row['enemy_0_action_id_start']=0
        self.assertIn('changing',dashboard.zombie_grab(self.view(row),2)[0])
        row['paired_pointer_end']=0
        self.assertIn('changing',dashboard.zombie_grab(self.view(row),2)[0])
        row['paired_pointer_end']=0x44DE90
        row['enemy_0_allocated']=0
        self.assertIn('unavailable',dashboard.zombie_grab(self.view(row),2)[0])
        fields={n:(a,f)for n,_,a,f in dashboard.build_fields(item_count=0)}
        self.assertEqual(fields['enemy_0_target_pointer'],(0x44DEB4,'I'))
        self.assertEqual(fields['enemy_0_paired_pointer'],(0x44E9CC,'I'))
        self.assertEqual(fields['enemy_0_animation_clip'],(0x44E082,'H'))
        self.assertEqual(fields['paired_mode'],(0x4C635B,'B'))
        self.assertNotIn('enemy_0_animation',fields)

    def test_phase_labels_and_unknown_family(self):
        self.assertIn('aligning',dashboard.enemy_action(1,2,0,1))
        self.assertIn('biting',dashboard.enemy_action(1,2,2,3))
        self.assertIn('Releasing',dashboard.enemy_action(1,2,2,4))
        self.assertIn('attack cooldown',dashboard.enemy_action(1,1,31,1))
        self.assertIn('proximity wake',dashboard.enemy_action(1,1,34,1))
        self.assertIn('Door',dashboard.enemy_action(1,7,3,1))
        self.assertIn('Not decoded',dashboard.enemy_action(0x20,2,0,3))

    def test_attack_category_and_observed_grab_have_useful_labels(self):
        self.assertEqual(dashboard.enemy_action(1,2,3,1),'Attacking · variant 3 (pose unverified)')
        self.assertEqual(dashboard.enemy_action(1,2,1,3),'Grabbing / biting')
        self.assertNotIn('rear',dashboard.enemy_action(1,2,1,3))
        self.assertEqual(dashboard.enemy_action(1,2,6,1),'Attempting grab')
        self.assertEqual(dashboard.enemy_action(1,2,1,6),'Releasing grab / recovering')
        row=sample()
        for suffix in ('','_start'):
            row['enemy_0_action_category'+suffix]=2
            row['enemy_0_action_id'+suffix]=3
        self.assertIn('Attacking',self.view(row)['enemies'][0]['action'])
        self.assertEqual(dashboard.zombie_grab(self.view(row))[0],'No')

    def test_observed_getting_up_is_phase_specific(self):
        self.assertEqual(dashboard.enemy_action(1,4,5,1),'Getting up')
        self.assertEqual(dashboard.enemy_action(1,4,5,0),'Starting to get up')
        self.assertIn('unresolved',dashboard.enemy_action(1,4,5,2))
        self.assertIn('Not decoded',dashboard.enemy_action(0x20,4,5,1))
        self.assertIn('Changing',dashboard.enemy_action(1,4,5,1,False))
        row=sample()
        for suffix in ('','_start'):
            row['enemy_0_action_category'+suffix]=4
            row['enemy_0_action_id'+suffix]=5
            row['enemy_0_action_phase'+suffix]=1
        self.assertEqual(self.view(row)['enemies'][0]['action'],'Getting up')

    def test_seated_idle_is_distinct_from_getting_up(self):
        self.assertEqual(dashboard.enemy_action(1,5,6,2),'Sitting idle')
        self.assertIn('waiting for activation',dashboard.enemy_action(1,5,6,1))
        self.assertIn('unresolved',dashboard.enemy_action(1,5,6,3))
        self.assertIn('Not decoded',dashboard.enemy_action(0x20,5,6,2))
        self.assertIn('Changing',dashboard.enemy_action(1,5,6,2,False))
        row=sample()
        for suffix in ('','_start'):
            row['enemy_0_action_category'+suffix]=5
            row['enemy_0_action_id'+suffix]=6
            row['enemy_0_action_phase'+suffix]=2
        self.assertEqual(self.view(row)['enemies'][0]['action'],'Sitting idle')
        for suffix in ('','_start'):
            row['enemy_0_action_category'+suffix]=4
            row['enemy_0_action_id'+suffix]=5
            row['enemy_0_action_phase'+suffix]=1
        self.assertEqual(self.view(row)['enemies'][0]['action'],'Getting up')

    def test_body_removal_hides_enemy_and_reuse_restores_it(self):
        row=sample()
        row['enemy_0_action_category']=row['enemy_0_action_category_start']=4
        for action in (7,8,9,10,11):
            row['enemy_0_action_id']=row['enemy_0_action_id_start']=action
            self.assertEqual(self.view(row)['enemies'],[])
        row['enemy_0_action_id']=row['enemy_0_action_id_start']=5
        self.assertEqual(len(self.view(row)['enemies']),1)
        row['enemy_0_action_id']=row['enemy_0_action_id_start']=7
        row['enemy_0_type']=0x20
        self.assertEqual(len(self.view(row)['enemies']),1)
        row['enemy_0_type']=1
        row['enemy_0_action_id_start']=5
        self.assertEqual(len(self.view(row)['enemies']),1)


        for category,action in ((3,5),(4,1),(4,5),(4,12),(5,6)):
            self.assertFalse(dashboard.body_removal_state(1,category,action))

    def test_down_after_damage_is_not_body_removal(self):
        self.assertEqual(dashboard.enemy_action(1,3,2,1),'Down after damage')
        self.assertNotEqual(dashboard.enemy_action(1,3,2,0),'Down after damage')
        self.assertIn('Not decoded',dashboard.enemy_action(0x20,3,2,1))
        self.assertFalse(dashboard.body_removal_state(1,3,2))
        row=sample()
        for suffix in ('','_start'):
            row['enemy_0_action_category'+suffix]=3
            row['enemy_0_action_id'+suffix]=2
        self.assertEqual(self.view(row)['enemies'][0]['action'],'Down after damage')
        self.assertEqual(self.view(row)['enemies'][0]['health'],1020)

    def test_source_addresses_are_actual_fields(self):
        self.assertIn('0x004C6AA4',dashboard.item_source(1,0))
        self.assertIn('0x003E1C80',dashboard.item_source(1))
        self.assertIn('0x003E1C84',dashboard.item_source(1))
        enemy=self.view()['enemies'][0]
        self.assertIn(f'0x{int(enemy["base"],16)+0x580:08X}',dashboard.enemy_source(enemy))

    def test_doors_do_not_guess_health_slot_from_static_index(self):
        self.scenario['rooms']['0400100']['doors']=[dict(index=0,kind_raw=0,
            polygon_xz=[[0,0],[10,0],[10,10],[0,10]],candidate_target_room='0400200')]
        row=sample();row['door_hp_1_1']=2500
        door=self.view(row)['doors'][0]
        self.assertEqual(door['id'],'0400100:region0')
        self.assertEqual((door['a'],door['b']),(5,5))
        self.assertIsNone(door['health'])
        self.scenario['rooms']['0400100']['doors'][0]['field_0x30_raw']=1
        self.assertEqual(self.view(row)['doors'][0]['health'],2500)
        self.assertEqual(self.view(row)['doors'][0]['id'],'0400100:D1')
        self.assertEqual(self.view(row)['doors'][0]['health_slot'],'0x004c1802')
        row['door_hp_1_1']=2300
        self.assertEqual(self.view(row)['doors'][0]['health'],2300)
        self.scenario['rooms']['0400100']['doors'][0]['field_0x30_raw']=32
        self.assertIsNone(self.view(row)['doors'][0]['health'])

    def test_door_health_is_room_banked_and_signed(self):
        region=dict(index=9,kind_raw=0,field_0x30_raw=0,
                    polygon_xz=[[0,0],[10,0],[10,10],[0,10]])
        self.scenario['rooms']['0400100']['doors']=[region]
        self.scenario['rooms']['0400200']=dict(room(),doors=[region])
        fields={n:(a,f)for n,_,a,f in dashboard.build_fields(item_count=0,scenario=self.scenario)}
        self.assertEqual(fields['door_hp_1_0'],(0x4C1800,'h'))
        self.assertEqual(fields['door_hp_2_0'],(0x4C1840,'h'))
        row=sample();row['door_hp_1_0']=2500;row['door_hp_2_0']=-1
        self.assertEqual(self.view(row)['doors'][0]['health'],2500)
        row['resource_room']=row['resource_room_start']=2
        self.assertEqual(self.view(row)['doors'][0]['health'],-1)
        self.assertIsNone(dashboard.door_health_binding('0400200',dict(region,kind_raw=1)))

    def test_doors_switch_with_current_room(self):
        region=dict(index=1,kind_raw=0,polygon_xz=[[0,0],[10,0],[10,10],[0,10]])
        self.scenario['rooms']['0400100']['doors']=[region]
        self.assertEqual(len(self.view()['doors']),1)
        row=sample();row['resource_room']=row['resource_room_start']=2
        self.assertEqual(self.view(row)['doors'],[])

    def test_door_state_and_lock_bindings(self):
        region=dict(index=9,kind_raw=0,field_0x30_raw=2,
                    polygon_xz=[[0,0],[10,0],[10,10]])
        self.scenario['rooms']['0400100']['doors']=[region,dict(region,index=10)]
        fields={name:(addr,fmt)for name,_,addr,fmt in dashboard.build_fields(scenario=self.scenario)}
        self.assertEqual(fields['door_phase_2'],(0x4C38C1,'B'))
        self.assertEqual(fields['door_activity_2'],(0x4C38C4,'B'))
        self.assertEqual(fields['door_locks_1'],(0x4DA30C,'H'))
        names=[f[0]for f in dashboard.build_fields(scenario=self.scenario)]
        self.assertEqual(names.count('door_phase_2'),1)
        row=sample();row.update(door_phase_2=0,door_activity_2=0,door_locks_1=4)
        door=self.view(row)['doors'][0]
        self.assertEqual((door['state'],door['lock']),('Closed','Locked'))
        row.update(door_phase_2=2,door_locks_1=8)
        self.assertEqual(self.view(row)['doors'][0]['state'],'Open')
        self.assertEqual(self.view(row)['doors'][0]['lock'],'Unlocked')
        for phase,activity in [(1,0),(2,1),(2,2),(0,1)]:
            row.update(door_phase_2=phase,door_activity_2=activity)
            self.assertEqual(self.view(row)['doors'][0]['state'],'Transition')
        row['door_phase_2']=99
        self.assertEqual(self.view(row)['doors'][0]['state'],'Unknown')
        row.pop('door_locks_1')
        self.assertEqual(self.view(row)['doors'][0]['lock'],'Unknown')
        region['field_0x30_raw']=16
        self.assertIsNone(dashboard.door_state_binding('0400100',region))

    def test_door_locks_are_room_banked_runtime_state_is_current_room(self):
        region=dict(index=0,kind_raw=2,field_0x30_raw=0,polygon_xz=[[0,0],[10,0],[10,10]])
        self.scenario['rooms']['0400100']['doors']=[region]
        self.scenario['rooms']['0400200']['doors']=[region]
        row=sample();row.update(door_phase_0=2,door_activity_0=0,door_locks_1=1,door_locks_2=0)
        self.assertEqual(self.view(row)['doors'][0]['lock'],'Locked')
        row['resource_room']=row['resource_room_start']=2
        self.assertEqual(self.view(row)['doors'][0]['lock'],'Unlocked')
        self.assertIn('0x004DA318',self.view(row)['doors'][0]['state_source'])

    def test_memory_fields_and_player_stride(self):
        one = {n: a for n,_,a,_ in dashboard.build_fields(item_count=2)}
        two = {n: a for n,_,a,_ in dashboard.build_fields(player=2,item_count=2)}
        self.assertEqual(two['health']-one['health'], 0x1100)
        self.assertEqual(one['item_2_collected'], 0x3E1C60+0x3C+0x24)
        self.assertEqual(one['enemy_46_action_category'],0x4753F0+0x48)
        self.assertEqual(two['paired_pointer']-one['paired_pointer'],0x1100)
        self.assertNotIn(0x4753F0+0xCF0, one.values())
        self.assertNotIn('player_animation_candidate',one)
        self.assertNotIn('cheat_animation_address_raw',one)
        self.assertEqual(one['condition_variant'],0x4C69C2)
        self.assertEqual(one['action_category'],0x4C5E18)
        self.assertEqual(one['animation_clip'],0x4C6002)
        self.assertEqual(one['animation_selector'],0x4C6330)
        self.assertEqual(two['animation_clip']-one['animation_clip'],0x1100)
        formats={n:f for n,_,_,f in dashboard.build_fields(item_count=0)}
        self.assertEqual(formats['condition_variant'],'B')
        with self.assertRaises(ValueError): dashboard.build_fields(enemy_bases=[0x2000000])

    def test_difficulty_changes_inventory_decoding(self):
        row = sample(); row['inventory_0'] = 8
        self.assertIn('Bolt Cutter', self.view(row)['inventory'][0]['name'])
        self.assertIn('Handgun', self.view(row, difficulty='NORMAL')['inventory'][0]['name'])

    def test_auto_difficulty_all_four_and_runtime_model_priority(self):
        for raw,name in enumerate(dashboard.DIFFICULTIES):
            row=sample();row['difficulty_start']=row['difficulty_raw']=raw
            row['inventory_0']=8
            view=self.view(row)
            self.assertEqual(view['difficulty'],name)
            expected=dashboard.offline_names(name)[8]
            self.assertEqual(view['inventory'][0]['name'],expected+' [table fallback]')
            row.update(item_8_entry=8,item_8_appearance=0x012c,item_8_a=20.,item_8_b=20.,
                       item_8_collected=0,item_8_uses=2,item_8_behavior=45)
            view=self.view(row)
            self.assertEqual(view['inventory'][0]['name'],'Green Herb')
            self.assertEqual(view['inventory'][0]['label_source'],'runtime appearance/model')
            self.assertEqual(view['inventory'][0]['uses'],2)

    def test_auto_difficulty_unknown_and_snapshot_change_no_easy_fallback(self):
        for start,end in ((0,2),(7,7),(None,None)):
            row=sample();row.update(difficulty_start=start,difficulty_raw=end,inventory_0=8)
            self.assertIsNone(self.view(row)['difficulty'])
            self.assertEqual(self.view(row)['inventory'][0]['name'],'Unknown entry 08')
        self.assertEqual(dashboard.resolve_difficulty({},'HARD'),('HARD','manual override'))

    def test_unknown_model_and_invalid_record_do_not_invent_runtime_type(self):
        row=sample();row['item_1_appearance']=0xffff
        self.assertEqual(self.view(row)['inventory'][0]['name'],'Unknown model FFFF')
        row['item_1_entry']=0
        self.assertEqual(self.view(row)['visible_items'],[])
        self.assertIsNone(self.view(row)['inventory'][0]['uses'])

    def test_difficulty_read_fields(self):
        fields={n:(a,f) for n,_,a,f in dashboard.build_fields(item_count=0)}
        self.assertEqual(fields['difficulty_start'],(0x4DB44A,'B'))
        self.assertEqual(fields['difficulty_raw'],(0x4DB44A,'B'))

    def test_entire_creature_pool_and_legacy_alignment(self):
        self.assertEqual(len(dashboard.ENEMY_BASES),50)
        self.assertEqual(dashboard.ENEMY_BASES[46:],(0x4753F0,0x4761A0,0x476F50,0x477D00))
        row=sample()
        for i in (1,10,49):
            row.update({f'enemy_{i}_a':20.,f'enemy_{i}_b':20.,f'enemy_{i}_type':0x41,
                        f'enemy_{i}_health':100,f'enemy_{i}_animation':36,
                        f'enemy_{i}_allocated_start':1,f'enemy_{i}_allocated':1,
                        f'enemy_{i}_pool_id':i,f'enemy_{i}_update_gate':0})
        self.assertEqual([e['slot']for e in self.view(row)['enemies']],[0,1,10,49])

        self.assertEqual(self.view(row)['enemies'][-1]['update_gate'],0)
        row['enemy_10_allocated']=0
        row['enemy_49_pool_id']=48
        self.assertEqual([e['slot']for e in self.view(row)['enemies']],[0,1])
        row['enemy_1_allocated_start']=0
        self.assertEqual([e['slot']for e in self.view(row)['enemies']],[0])

    def test_live_spawned_item_outside_static_entry_list_is_visible(self):
        row=sample();row.update(item_200_entry=200,item_200_appearance=0x12C,
            item_200_a=20.,item_200_b=20.,item_200_uses=1,item_200_collected=0,item_200_behavior=0)
        self.assertNotIn(200,dashboard.offline_names('EASY'))
        self.assertIn(200,[i['index'] for i in self.view(row)['visible_items']])

    def test_outside_elephant_and_missing_coordinates_remain_detected(self):
        row=sample();row.update(enemy_0_a=120.,enemy_0_b=120.,enemy_0_type=0x20,
            enemy_0_type_start=0x20,enemy_0_variant=0,enemy_0_variant_start=0,
            enemy_0_behavior_handler=0x61F210,enemy_0_behavior_handler_start=0x61F210,
            enemy_0_action_category=4,enemy_0_action_category_start=4,
            enemy_0_action_id=7,enemy_0_action_id_start=7)
        enemy=self.view(row)['enemies'][0]
        self.assertFalse(enemy['on_map'])
        self.assertIn('Outside mesh',enemy['location'])

        self.assertEqual(enemy['type_raw'],0x20)
        for a,b in ((0.,0.),(float('nan'),120.)):
            row.update(enemy_0_a=a,enemy_0_b=b)
            enemy=self.view(row)['enemies'][0]
            self.assertEqual(enemy['location'],'Position unavailable')
            self.assertIsNone(enemy['distance'])

    def test_all_wild_things_cached_rooms_and_doors(self):
        import json
        scenario=json.loads(dashboard.MAP.read_text())
        self.assertEqual(len(scenario['rooms']),34)
        self.assertEqual(scenario['coverage']['errors'],[])
        self.assertEqual(sum(len(r['doors'])for r in scenario['rooms'].values()),59)
        fields=dashboard.build_fields(item_count=0,scenario=scenario)
        self.assertTrue(any(n=='door_hp_26_0'for n,_,_,_ in fields))
        self.assertTrue(any(n=='door_hp_1_3'for n,_,_,_ in fields))
        for rid,room_data in scenario['rooms'].items():
            self.assertTrue(room_data['geometry']['ground_candidate']['triangles'])
            row=sample()
            row.update(resource_room=int(rid[3:5]),resource_room_start=int(rid[3:5]),
                       resource_variant=int(rid[5:]),resource_variant_start=int(rid[5:]))
            self.assertEqual(dashboard.model(row,scenario,self.catalog)['room'],rid)

    def test_kind_two_doors_keep_destination_unknown(self):
        import json
        scenario=json.loads(dashboard.MAP.read_text())
        door=next(d for d in scenario['rooms']['0400100']['doors']if d['kind_raw']==2)
        binding=dashboard.door_health_binding('0400100',door)
        row=sample();row[binding[0]]=1900
        result=dashboard.mapped_doors({'doors':[door]},'0400100',row)[0]
        self.assertEqual(result['health'],1900)
        self.assertEqual(result['target'],'unknown')

    def test_worker_reads_only_held_item_reference_beyond_world_range(self):
        stop=threading.Event();messages=queue.Queue(maxsize=10);requested=[]
        class Pine:
            def __init__(self,port):self.sock=self
            def settimeout(self,t):pass
            def string(self,op):return 'SLUS_209.84'
            def close(self):pass
            def snapshot(self,fields):
                requested.append(fields)
                if len(requested)==1:return dict(sample(),inventory_4=150,emulator_status_raw=1)
                stop.set()
                return dict(item_150_entry=150,item_150_entry_start=150,
                    item_150_appearance=0x19B,item_150_appearance_start=0x19B,
                    item_150_allocated=1,item_150_allocated_start=1,
                    item_150_behavior=27,item_150_behavior_start=27,
                    item_150_a=0.,item_150_b=0.,item_150_uses=1,item_150_collected=1,
                    inventory_4_end=150,emulator_status_raw=1)
        with patch.object(dashboard,'ReadOnlyPine',Pine):
            dashboard.worker(28011,5,dashboard.build_fields(item_count=1),stop,messages)
        self.assertEqual(len(requested),2)
        names=[n for n,_,_,_ in requested[1]]
        self.assertTrue(all(n.startswith('item_150_') or n.startswith('inventory_') for n in names))
        row=next(v for k,v in list(messages.queue) if k=='sample')
        view=self.view(row)
        self.assertEqual(view['inventory'][4]['item_id'],'0x019B')
        self.assertEqual(view['inventory'][4]['personal_owner'],'Alyssa [prob.]')
        row['inventory_4_end']=151
        self.assertEqual(self.view(row)['inventory'][4]['name'],'Changing / unavailable')

    def test_worker_supports_paused_read_only(self):
        stop = threading.Event(); messages = queue.Queue(maxsize=10)
        class Pine:
            def __init__(self, port): self.sock=self
            def settimeout(self, timeout): pass
            def string(self, opcode): return 'SLUS_209.84'
            def snapshot(self, fields): stop.set(); return dict(sample(),emulator_status_raw=1)
            def close(self): pass
        with patch.object(dashboard,'ReadOnlyPine',Pine):
            dashboard.worker(28011,5,dashboard.build_fields(item_count=1),stop,messages)
        output = list(messages.queue)
        self.assertTrue(any(kind=='sample' and value['emulator_status_raw']==1 for kind,value in output))


class DashboardUITests(unittest.TestCase):
    def test_unknown_held_references_capture_only_existing_targeted_fields(self):
        import json,tempfile
        root=tk.Tk();root.withdraw()
        try:
            args=argparse.Namespace(port=28011,hz=5,player=1,difficulty='EASY',item_count=1,
                                    enemy_bases=list(dashboard.ENEMY_BASES),virus_max=None)
            app=dashboard.Dashboard(root,{'rooms':{'0400100':room()}},dashboard.load_catalog(),args)
            app.sample=sample();app.sample.update(_monotonic=1.,inventory_4=127,
                item_127_a=0.,item_127_entry=0,item_127_entry_start=0,
                item_127_appearance=0x19B,item_127_appearance_start=0x19B,
                item_127_behavior=27,item_127_behavior_start=27,
                item_127_allocated=0,item_127_allocated_start=0)
            with tempfile.TemporaryDirectory(dir=dashboard.ROOT/'derived') as folder,patch.object(dashboard,'ROOT',Path(folder)):
                app.refresh()
                path=Path(folder)/'derived/runtime/unresolved_inventory.json'
                raw=path.read_text();capture=json.loads(raw)
                self.assertEqual(capture['failures'][0]['entry'],127)
                self.assertIn('record entry mismatch',capture['failures'][0]['diagnostic'])
                self.assertIn('allocation marker zero',capture['failures'][0]['diagnostic'])
                self.assertEqual(capture['sample']['item_127_appearance'],0x19B)
                self.assertNotIn('enemy_0_a',capture['sample'])
                self.assertNotIn('item_1_a',capture['sample'])
                self.assertEqual(app.view['inventory'][4]['name'],'Unknown entry 7F')
                self.assertIsNone(app.view['inventory'][4]['item_id'])
                app.sample['_monotonic']=2.;app.refresh()
                self.assertEqual(path.read_text(),raw)
                self.assertIsNone(app.thread)
        finally:root.destroy()

    def test_details_remain_scrollable_and_copyable_during_refresh(self):
        root=tk.Tk();root.withdraw()
        try:
            args=argparse.Namespace(port=28011,hz=5,player=1,difficulty='EASY',item_count=1,
                                    enemy_bases=list(dashboard.ENEMY_BASES),virus_max=None)
            app=dashboard.Dashboard(root,{'rooms':{'0400100':room()}},dashboard.load_catalog(),args)


            root.geometry('1000x800+10000+10000');root.deiconify();root.update()
            text='\n'.join(f'Line {i}: full details' for i in range(100))
            app.set_details(text);root.update()
            app.details.yview_moveto(.5)
            root.update()
            app.details.tag_add('sel','2.0','2.end')
            before=app.details.yview()
            selection=app.details.tag_ranges('sel')
            app.set_details(text)
            self.assertEqual(app.details.yview(),before)
            self.assertEqual(app.details.tag_ranges('sel'),selection)
            app.copy_details()
            self.assertEqual(root.clipboard_get(),'Line 1: full details')
            app.set_details(text+'\nChanged live field',preserve_view=True)
            self.assertAlmostEqual(app.details.yview()[0],before[0],places=2)
            self.assertEqual(app.details.tag_ranges('sel'),selection)
            root.update()
            before_scroll=app.details.yview()[0]
            app.scroll_details(argparse.Namespace(delta=-120))
            root.update()
            self.assertGreater(app.details.yview()[0],before_scroll)
            app.select_details();app.copy_details()
            self.assertEqual(root.clipboard_get(),text+'\nChanged live field')
            self.assertEqual(app.details.cget('state'),'disabled')
        finally:root.destroy()

    def test_outside_enemy_hidden_and_inside_enemy_has_facing_arrow(self):
        root=tk.Tk();root.withdraw()
        try:
            args=argparse.Namespace(port=28011,hz=5,player=1,difficulty='EASY',item_count=1,
                enemy_bases=list(dashboard.ENEMY_BASES),virus_max=None)
            app=dashboard.Dashboard(root,{'rooms':{'0400100':room()}},dashboard.load_catalog(),args)
            app.sample=sample();app.sample.update(enemy_0_a=120.,enemy_0_b=120.,
                enemy_0_type=0x20,enemy_0_type_start=0x20,
                enemy_0_behavior_handler=0x61F210,enemy_0_behavior_handler_start=0x61F210,
                enemy_0_target_pointer=0x4C5E10,
                enemy_0_heading=16384,enemy_0_variant=0,enemy_0_variant_start=0)
            app.refresh()
            rows=app.tables['Enemies'].get_children()
            self.assertEqual(len(rows),1)
            self.assertIn('Outside mesh',app.tables['Enemies'].item(rows[0],'values')[-2])
            self.assertEqual(len(app.canvas.find_withtag('external_enemy')),0)
            self.assertEqual(len(app.canvas.find_withtag('facing')),0)
            app.sample['enemy_0_heading']=None;app.refresh()
            self.assertEqual(len(app.canvas.find_withtag('external_enemy')),0)
            self.assertEqual(len(app.canvas.find_withtag('facing')),0)
            app.sample['enemy_0_heading']=16384
            app.sample['enemy_0_target_pointer']=0x4C6F10;app.refresh()
            self.assertEqual(len(app.canvas.find_withtag('external_enemy')),0)
            self.assertEqual(len(app.canvas.find_withtag('facing')),0)
            self.assertEqual(len(app.tables['Enemies'].get_children()),1)
            app.sample.update(enemy_0_a=30.,enemy_0_b=30.);app.refresh()
            self.assertTrue(app.view['enemies'][0]['on_map'])
            arrows=app.canvas.find_withtag('facing')
            self.assertEqual(len(arrows),1)
            self.assertEqual(app.canvas.itemcget(arrows[0],'arrow'),'last')
            x1,y1,x2,y2=app.canvas.coords(arrows[0])
            self.assertGreater(x2,x1)
            self.assertAlmostEqual(y2,y1)
            app.sample['enemy_0_allocated']=0;app.refresh()
            self.assertEqual(len(app.tables['Enemies'].get_children()),0)
            self.assertEqual(len(app.canvas.find_withtag('facing')),0)
        finally:root.destroy()

    def test_door_outline_marker_and_label_follow_live_table_states(self):
        root=tk.Tk();root.withdraw()
        try:
            args=argparse.Namespace(port=28011,hz=5,player=1,difficulty='EASY',item_count=1,
                                    enemy_bases=list(dashboard.ENEMY_BASES),virus_max=None)
            scene={'rooms':{'0400100':dict(room(),doors=[dict(index=0,kind_raw=0,
                polygon_xz=[[0,0],[10,0],[10,10],[0,10]],field_0x30_raw=0)])}}
            app=dashboard.Dashboard(root,scene,dashboard.load_catalog(),args)
            app.sample=sample()
            for phase,activity,flags,state,color in [(0,0,1,'Closed','Locked'),
                    (0,0,0,'Closed','Unlocked'),(2,0,0,'Open','Open'),
                    (1,0,0,'Transition','Transition'),(99,0,0,'Unknown','Unknown')]:
                app.sample.update(door_phase_0=phase,door_activity_0=activity,door_locks_1=flags)
                app.refresh()
                self.assertEqual(app.view['doors'][0]['state'],state)
                expected=dashboard.DOOR_COLORS[color]
                outline,marker,label=app.canvas.find_withtag('doors')
                self.assertEqual(app.canvas.itemcget(outline,'outline'),expected)
                self.assertEqual(app.canvas.itemcget(marker,'fill'),expected)
                self.assertEqual(app.canvas.itemcget(label,'fill'),expected)
                values=app.tables['Doors'].item(app.tables['Doors'].get_children()[0],'values')
                self.assertEqual(values[3],state)
            self.assertIsNone(app.thread)
        finally:root.destroy()

    def test_every_cached_resource_renders_in_auto_mode(self):
        import json
        scenario=json.loads(dashboard.MAP.read_text())
        root=tk.Tk();root.withdraw()
        try:
            args=argparse.Namespace(port=28011,hz=5,player=1,difficulty='AUTO',item_count=125,
                                    enemy_bases=list(dashboard.ENEMY_BASES),virus_max=None)
            app=dashboard.Dashboard(root,scenario,dashboard.load_catalog(),args)
            for rid in scenario['rooms']:
                row=sample();row.update(resource_room=int(rid[3:5]),resource_room_start=int(rid[3:5]),
                                       resource_variant=int(rid[5:]),resource_variant_start=int(rid[5:]))
                app.sample=row;app.refresh();root.update_idletasks()
                self.assertEqual(app.view['room'],rid)
                self.assertGreater(len(app.canvas.find_all()),1)
                self.assertEqual(len(app.tables['Doors'].get_children()),len(scenario['rooms'][rid]['doors']))
            self.assertIsNone(app.thread)
        finally:root.destroy()

    def test_offline_ui_and_map_updates(self):
        root = tk.Tk(); root.withdraw()
        try:
            args = argparse.Namespace(port=28011,hz=5,player=1,difficulty='EASY',item_count=1,
                                      enemy_bases=list(dashboard.ENEMY_BASES),virus_max=None)
            app = dashboard.Dashboard(root,{'rooms': {'0400100':room()}},dashboard.load_catalog(),args)
            root.update_idletasks()
            app.sample = sample(); app.refresh()
            self.assertEqual(app.view['room'], '0400100')
            self.assertGreater(len(app.canvas.find_all()), 5)
            self.assertEqual(len(app.tables['Inventory'].get_children()), 9)
            self.assertEqual(len(app.tables['Enemies'].get_children()), 1)
            enemy_row=app.tables['Enemies'].item(app.tables['Enemies'].get_children()[0],'values')
            self.assertEqual(len(enemy_row),15)
            self.assertIn('Pursuing target',enemy_row[3])
            self.assertEqual(enemy_row[4:9],('1/4','1','0x2050','16','0x0017'))
            app.sample['enemy_0_action_id']=99;app.refresh()
            self.assertIn('Changing',app.tables['Enemies'].item(app.tables['Enemies'].get_children()[0],'values')[3])
            app.sample['enemy_0_action_id_start']=99;app.refresh()
            self.assertEqual(app.tables['Enemies'].item(app.tables['Enemies'].get_children()[0],'values')[3],'Not decoded')
            app.sample.update(status_1=0x84,status_3=4);app.refresh()
            rows=[app.tables['Player'].item(child,'values')for child in app.tables['Player'].get_children()]
            labels={row[0]for row in rows}
            self.assertTrue({'Health','Virus','Bleeding','Downed','Current action'}<=labels)
            self.assertNotIn('Movement',labels)
            self.assertTrue({'Contact','Grab-related','Grab/forced-state','Target-selection exclusion',
                             'Interaction cancellation','Status byte 0','Model ID'}.isdisjoint(labels))
            self.assertTrue(all(len(row)==3 and row[2].startswith('0x')for row in rows))
            self.assertIn('Not decoded',next(row[1]for row in rows if row[0]=='Current action'))
            self.assertFalse(any(row[0].startswith('Set status flags')for row in rows))
            app.scenario['rooms']['0400100']['doors']=[dict(index=0,kind_raw=0,
                polygon_xz=[[0,0],[10,0],[10,10],[0,10]],field_0x30_raw=0)]
            app.sample['door_hp_1_0']=2500;app.refresh()
            self.assertEqual(len(app.tables['Doors'].get_children()),1)
            self.assertEqual(len(app.canvas.find_withtag('doors')),3)
            before = len(app.canvas.find_all())
            app.sample['item_1_collected'] = 1; app.refresh()
            self.assertLess(len(app.canvas.find_all()), before)
            app.sample['resource_room']=app.sample['resource_room_start']=12; app.refresh()
            self.assertIsNone(app.view['room'])
            self.assertEqual(len(app.canvas.find_all()), 1)
            self.assertIsNone(app.thread)
        finally: root.destroy()


if __name__=='__main__': unittest.main()
