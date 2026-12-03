"""Gate question identity is distinct from ordinary inventory UI state."""
import unittest
from src.environment.notebook_gate_state import read_state


class Client:
    def __init__(self):
        self.values=dict(files=4,events=128,world_events=0,pointer=8088752,mode=2,tab=2,kind=0,
            active=0,room=3,gate_allocated=1,gate_type=0,gate_phase=1,gate_choice=1,
            gate_delay=0,gate_handler=0x732710,gate_message=3,gate_event=33)
    def read(self,fields):return {field.name:self.values[field.name] for field in fields}


class GateStateTests(unittest.TestCase):
    def test_other_room_actor_reuse_does_not_invalidate_document_flags(self):
        client=Client();client.values['room']=2;read=client.read
        def changing(fields):
            client.values['gate_phase']+=1
            return read(fields)
        client.read=changing;state=read_state(client)
        self.assertTrue(state['valid']);self.assertTrue(state['notebook_owned'])
        self.assertFalse(state['gate_prompt_visible'])
    def test_question_in_gameplay_selector(self):
        state=read_state(Client())
        self.assertTrue(state['gate_prompt_visible']);self.assertTrue(state['gate_prompt_ready'])
        self.assertEqual(state['gate_choice'],1);self.assertFalse(state['gate_solved'])

    def test_reused_slot_is_not_gate_question(self):
        for field,value in (('gate_handler',0),('gate_message',7),('gate_type',1),('room',1),('gate_allocated',0)):
            with self.subTest(field=field):
                client=Client();client.values[field]=value
                self.assertFalse(read_state(client)['gate_prompt_visible'])

    def test_completed_native_event_is_separate(self):
        client=Client();client.values.update(world_events=1,gate_phase=5)
        state=read_state(client)
        self.assertTrue(state['gate_solved']);self.assertFalse(state['gate_prompt_visible'])


if __name__=='__main__':unittest.main()
