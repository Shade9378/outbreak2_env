import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from player_action_labels import player_action, ENTRIES
import training_dashboard as dashboard


def sample(category=1, action=3, phase=1):
    s=dict(action_category=category,action_id=action,action_phase=phase,player_allocated=1)
    s.update({k+'_start':v for k,v in list(s.items())})
    return s


class HumanActionTests(unittest.TestCase):
    def test_weapon_ready_turns_and_transition_are_phase_scoped(self):
        for action,phase,label,confidence in (
            (5,51,'Turn right while weapon ready','PROBABLE'),
            (6,61,'Turn left while weapon ready','USER-OBSERVED'),
            (9,2,'Weapon-ready turn/stop transition','PROBABLE')):
            text=player_action(sample(2,action,phase))
            self.assertIn(label,text)
            self.assertIn(confidence,text)
            self.assertNotIn(label,player_action(sample(2,action,phase+1)))
            changing=sample(2,action,phase);changing['action_phase_start']=phase+1
            self.assertEqual(player_action(changing),'Changing / unavailable')
        self.assertIn('direction unresolved',player_action(sample(2,9,2)))

    def test_tentative_turn_directions_keep_signed_heading_evidence(self):
        for action,direction,sign in ((1,'right','negative'),(2,'left','positive')):
            label=player_action(sample(1,action))
            self.assertIn('PROBABLE',label)
            self.assertIn(f'{sign} heading',label)
            self.assertIn('tentative user observation',label)
            self.assertEqual(dashboard.compact_cell(label,'Value',current_action=True),f'Turn {direction} [prob.]')
        changing=sample(1,2);changing['action_id_start']=1
        self.assertEqual(player_action(changing),'Changing / unavailable')

    def test_observed_push_is_distinct_from_tentative_melee_phase(self):
        label=player_action(sample(2,3,25))
        self.assertIn('USER-OBSERVED',label)
        self.assertEqual(dashboard.compact_cell(label,'Value',current_action=True),'Push against object [obs]')
        self.assertNotIn('Push',player_action(sample(2,3,24)))
        self.assertIn('Melee attack animation',player_action(sample(2,3,21)))
        changing=sample(2,3,25);changing['action_phase_start']=24
        self.assertEqual(player_action(changing),'Changing / unavailable')

    def test_observed_stun_gun_use_is_exact_state(self):
        for phase in (21,23):
            label=player_action(sample(2,18,phase))
            self.assertIn('USER-OBSERVED',label)
            self.assertEqual(dashboard.compact_cell(label,'Value',current_action=True),'Stun gun attack animation [obs]')
        self.assertNotIn('Stun gun attack animation',player_action(sample(2,18,22)))
        self.assertNotIn('Stun gun attack animation',player_action(sample(2,17,23)))
        changing=sample(2,18,23);changing['action_phase_start']=22
        self.assertEqual(player_action(changing),'Changing / unavailable')

    def test_tentative_melee_animation_is_exact_state(self):
        label=player_action(sample(2,3,21))
        self.assertIn('PROBABLE',label)
        self.assertIn('tentative user observation',label)
        self.assertEqual(dashboard.compact_cell(label,'Value',current_action=True),'Melee attack animation [prob.]')
        self.assertNotIn('Melee attack animation',player_action(sample(2,3,20)))
        self.assertNotIn('Melee attack animation',player_action(sample(2,2,21)))
        changing=sample(2,3,21);changing['action_phase_start']=20
        self.assertEqual(player_action(changing),'Changing / unavailable')

    def test_weapon_change_observation_is_exact_state(self):
        label=player_action(sample(1,47,1))
        self.assertIn('USER-OBSERVED',label)
        self.assertEqual(dashboard.compact_cell(label,'Value',current_action=True),'Weapon change [obs]')
        self.assertNotIn('Weapon change',player_action(sample(1,47,2)))
        self.assertNotIn('Weapon change',player_action(sample(1,46,1)))
        changing=sample(1,47,1);changing['action_id_start']=46
        self.assertEqual(player_action(changing),'Changing / unavailable')
        self.assertIn('Weapon ready',player_action(sample(2,1,1)))

    def test_attacked_observation_is_exact_state_and_coherent(self):
        label=player_action(sample(3,1,1))
        self.assertIn('USER-OBSERVED',label)
        self.assertEqual(dashboard.compact_cell(label,'Value',current_action=True),'Attacked [obs]')
        self.assertNotIn('Attacked',player_action(sample(3,1,2)))
        self.assertNotIn('Attacked',player_action(sample(3,2,1)))
        changing=sample(3,1,1);changing['action_phase_start']=0
        self.assertEqual(player_action(changing),'Changing / unavailable')

    def test_ready_transition_observations_and_rejected_equip_interpretation(self):
        for phase in (11,12,13):
            label=player_action(sample(2,0,phase))
            self.assertIn('USER-OBSERVED',label)
            self.assertIn('Weapon-ready transition',label)
            self.assertIn('into weapon ready',label)
        label=player_action(sample(2,0,10))
        self.assertIn('PROBABLE',label)
        self.assertIn('unverified family generalization',label)
        changing=sample(2,0,13);changing['action_id_start']=1
        self.assertEqual(player_action(changing),'Changing / unavailable')
        label=player_action(sample(2,1))
        self.assertIn('USER-OBSERVED',label)
        self.assertIn('Weapon ready',label)
        self.assertNotIn('equip',label)
        self.assertNotIn('Weapon change',label)
        self.assertEqual(dashboard.compact_cell(label,'Value',current_action=True),'Weapon ready [obs]')

    def test_user_observed_aim_transition_is_phase_scoped(self):
        label=player_action(sample(2,7,21))
        self.assertIn('USER-OBSERVED',label)
        self.assertIn('Weapon-ready transition',label)
        self.assertIn('direction unresolved',label)
        generalized=player_action(sample(2,7,20))
        self.assertIn('PROBABLE',generalized)
        self.assertIn('unverified family generalization',generalized)
        changing=sample(2,7,21);changing['action_phase_start']=20
        self.assertEqual(player_action(changing),'Changing / unavailable')
        compact=dashboard.compact_cell(label,'Value',current_action=True)
        self.assertEqual(compact,'Weapon-ready transition [obs]')

    def test_movement_and_confidence(self):
        self.assertIn('PROBABLE: Walking',player_action(sample()))
        for action in (6,7,8):
            self.assertIn('Running',player_action(sample(action=action)))
            self.assertNotIn('Backward',player_action(sample(action=action)))
        for action in (9,10,11):
            self.assertIn('Backward movement',player_action(sample(action=action)))
            self.assertNotIn('Running',player_action(sample(action=action)))
        self.assertIn('USER-OBSERVED Alyssa; other humans unverified',player_action(sample(action=6)))
        self.assertIn('negative heading',player_action(sample(action=1)))
        self.assertIn('phase meaning unresolved',player_action(sample()))

    def test_aliases_do_not_become_attacks(self):
        for action in (22,29,38,54):
            label=player_action(sample(2,action))
            self.assertIn('Idle / neutral',label)
            self.assertNotIn('Attacking',label)
        self.assertEqual(ENTRIES[1,0]['handler'],ENTRIES[1,12]['handler'])

    def test_missing_and_changing_samples(self):
        self.assertIn('Not decoded',player_action({}))
        s=sample();s['action_phase_start']=0
        self.assertEqual('Changing / unavailable',player_action(s))
        s=sample();s['player_allocated']=0;s['player_allocated_start']=0
        self.assertEqual('Inactive player slot',player_action(s))

    def test_unknowns_and_animation_ids_do_not_prove_poses(self):
        s=sample(17,0);s['animation_clip']=100
        self.assertIn('Not decoded',player_action(s))
        self.assertIn('No-op execution',player_action(sample(7,0)))
        self.assertIn('unchecked',player_action(sample(1,226)))
        self.assertIn('fire / reload unresolved',player_action(sample(2,2)))
        grabbed=player_action(sample(5,1))
        self.assertIn('USER-OBSERVED',grabbed)
        self.assertIn('Grabbed',grabbed)
        self.assertEqual(dashboard.compact_cell(grabbed,'Value',current_action=True),'Grabbed [obs]')
        self.assertNotIn('Grabbed',player_action(sample(5,2)))
        changing=sample(5,1);changing['action_id_start']=2
        self.assertEqual(player_action(changing),'Changing / unavailable')

    def test_player_fields_bracket_state_and_use_stride(self):
        first=dashboard.build_fields(player=1,item_count=0)
        second={n:a for n,_,a,_ in dashboard.build_fields(player=2,item_count=0)}
        names=[n for n,_,_,_ in first];addresses={n:a for n,_,a,_ in first}
        for name in ('action_category','action_id','action_phase','player_allocated'):
            self.assertLess(names.index(name+'_start'),names.index('position_a'))
            self.assertGreater(names.index(name),names.index('position_a'))
            self.assertEqual(second[name]-addresses[name],0x1100)
            self.assertEqual(addresses[name],addresses[name+'_start'])


if __name__=='__main__':unittest.main()
