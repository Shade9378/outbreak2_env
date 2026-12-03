"""Door versus local interaction discrimination; no emulator access."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from player_door_transition import door_transition,zoo_gate_loading_candidate as zoo_gate_loading


def sample(action=23,variant=1,mode=1):
    result=dict(player_allocated=1,action_category=1,action_id=action,action_phase=10,
                door_interaction_variant=variant,door_traversal_mode=mode)
    result.update({n+'_start':v for n,v in list(result.items())})
    return result


class DoorTransitionTests(unittest.TestCase):
    def test_zoo_running_load_requires_exact_observed_context(self):
        d=dict(room=3,player_action_valid=True,player_action=[1,6,2],door_interaction=dict(coherent=True,variant=2,mode=1))
        state=dict(valid=True,gate_solved=True)
        self.assertTrue(zoo_gate_loading(d,state));self.assertTrue(zoo_gate_loading(dict(d,room=4),state))
        for row in (dict(d,room=1),dict(d,player_action_valid=False),dict(d,player_action=[1,6,1]),
                    dict(d,player_action=[1,9,2]),dict(d,door_interaction=dict(coherent=False,variant=2,mode=1)),
                    dict(d,door_interaction=dict(coherent=True,variant=2,mode=0))):
            self.assertFalse(zoo_gate_loading(row,state))
        self.assertFalse(zoo_gate_loading(d,dict(valid=True,gate_solved=False)))
        self.assertFalse(zoo_gate_loading(d,dict(valid=False,gate_solved=True)))
        self.assertTrue(zoo_gate_loading(dict(d,player_action=[1,2,2]),state))

    def test_traversal_and_non_traversal_interaction(self):
        for action,variant in [(23,1),(23,2),(95,1),(42,7),(44,7),(103,26),
                               (42,31),(104,31),(104,41)]:
            result=door_transition(sample(action,variant))
            self.assertTrue(result['active'])
            self.assertTrue(result['control_unavailable'])
            self.assertEqual(result['confidence'],'PROBABLE')
        result=door_transition(sample(mode=0))
        self.assertFalse(result['active'])
        self.assertIsNone(result['control_unavailable'])

    def test_no_stale_metadata_or_door_motion_shortcut(self):
        result=door_transition(sample(action=3))
        self.assertFalse(result['active'])
        self.assertIsNone(result['control_unavailable'])
        self.assertIsNone(door_transition(sample(variant=7))['active'])
        self.assertIsNone(door_transition(sample(action=42,variant=49))['active'])
        self.assertFalse(door_transition(sample(action=42,variant=7,mode=0))['active'])
        self.assertFalse(door_transition(sample(action=42,variant=31,mode=0))['active'])
        self.assertIsNone(door_transition(sample(action=44,variant=31))['active'])
        self.assertIsNone(door_transition(sample(mode=3))['active'])
        self.assertIsNone(door_transition(dict(door_phase_0=1,door_activity_0=2))['active'])

    def test_changing_missing_inactive(self):
        for field in ['player_allocated','action_category','action_id','action_phase',
                      'door_interaction_variant','door_traversal_mode']:
            row=sample();row[field+'_start']=99
            self.assertIsNone(door_transition(row)['active'])
            del row[field]
            self.assertIsNone(door_transition(row)['active'])
        row=sample();row.update(player_allocated=0,player_allocated_start=0)
        self.assertIsNone(door_transition(row)['active'])



if __name__=='__main__':unittest.main()
