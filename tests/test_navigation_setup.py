"""Ablation writes remain narrow and fail closed on unknown actors or stale collisions."""
import struct
import unittest
from src.environment.navigation_setup import NavigationSetupBackend,setup_fields


class Memory:
    def __init__(self):
        self.values={0x4C6350:2000,0x3D4EFC:0x12000000};self.tick=0;self.writes=[]
    def read(self,fields):
        self.tick+=20
        return {field.name:self.tick if field.address==0x830D08 else self.values.get(field.address,0) for field in fields}
    def _request(self,payload):
        op,address=struct.unpack_from('<BI',payload)
        value=struct.unpack_from('<B' if op==4 else '<I',payload,5)[0]
        self.writes.append((address,value));self.values[address]=value
        return b''


class NavigationSetupTests(unittest.TestCase):
    def test_zoo_terminal_room_is_readonly_for_unverified_enemy_types(self):
        env,base=self.fixture();env.config=dict(learning_objective=dict(task=dict(success_mode='zoo_entry',zoo_room=4)))
        env.client.values.update({0x30095C:4,base+3:0x20})
        env.suppress();self.assertEqual(env.client.writes,[])

    def test_document_census_is_deferred_during_traversal_and_applied_when_free(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        from src.environment.telemetry_backend import TelemetryBackend
        env,_=self.fixture();env.setup_enabled=True;env.config={};env.document_verified=False
        env.document_status=None;env.documents=SimpleNamespace(apply=Mock(return_value=dict(room=1,disabled_this_read=[])))
        env.suppress=Mock();snapshot=SimpleNamespace(diagnostics=dict(room=1,control_blocked=True))
        with patch.object(TelemetryBackend,'read',return_value=snapshot):
            env.read();env.documents.apply.assert_not_called()
            snapshot.diagnostics['control_blocked']=False
            env.read();env.documents.apply.assert_called_once()

    def test_suppression_records_which_timed_input_it_cancelled(self):
        from types import SimpleNamespace
        env,_=self.fixture();env.controller=SimpleNamespace(duration=4,packet=17)
        env.suppress();interruption=env.input_interruption(17)
        self.assertEqual(interruption['reason'],'navigation_setup_suppression')
        self.assertEqual(interruption['tick'],20)
        self.assertIsNone(env.input_interruption(18))

    def fixture(self):
        env=NavigationSetupBackend.__new__(NavigationSetupBackend)
        env.client=Memory();env.setup_fields=setup_fields();env.setup_generation=1;env.setup_events=[]
        env.identity=lambda:None;env.release=lambda:None
        base=0x44DE90+49*0xDB0
        env.client.values.update({base:1,base+3:1,base+6:49,base+0x14:0x6C69D0})
        for slot,collected in ((1,0),(2,1)):
            item=0x3E1C60+(slot-1)*0x3C
            env.client.values.update({item-4:1,item:slot,item+0x24:collected})
        return env,base

    def test_removes_world_pickup_and_actor_without_granting_file_or_touching_held_item(self):
        env,base=self.fixture();env.suppress()
        self.assertEqual(env.client.values[base],0)
        self.assertEqual(env.client.values[0x3E1C60+0x24],1)
        self.assertEqual(env.client.values[0x3D4EFC],0x12000000)
        addresses={address for address,_ in env.client.writes}
        self.assertEqual(addresses,{base,base+0x115,base+0xCB0,0x3E1C60+0x24})
        count=len(env.client.writes);env.suppress()
        self.assertEqual(len(env.client.writes),count)

    def test_unknown_actor_prevents_all_writes(self):
        env,base=self.fixture();env.client.values[base+3]=0x20
        with self.assertRaisesRegex(RuntimeError,'unverified actor'):env.suppress()
        self.assertEqual(env.client.writes,[])

    def test_loading_cleanup_uses_ui_clock_with_frozen_game_clock(self):
        env,base=self.fixture();env.config=dict(notebook_gate=True);read=env.client.read
        def loading(fields):
            values=read(fields)
            for field in fields:
                if field.address==0x830D08:values[field.name]=100.
                if field.address==0x300974:values[field.name]=env.client.tick
            return values
        env.client.read=loading;env.suppress()
        self.assertEqual(env.client.values[base],0)

    def test_leftover_attack_registration_fails_verification(self):
        env,base=self.fixture();env.client.values.update({0x4065E0+8:base,0x4065E0+0xC:1})
        with self.assertRaisesRegex(RuntimeError,'attack registrations'):env.suppress()

if __name__=='__main__':unittest.main()
