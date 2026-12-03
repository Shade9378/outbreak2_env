"""Guard the targeted private-instance zombie write and typed address layout."""

from pathlib import Path
from types import SimpleNamespace
import struct
import unittest
from unittest.mock import patch
import numpy as np

from tools.probe_door_stall import Session, actor_fields, POOL, STRIDE
from tools.diagnose_door_stall import pose


class DoorStallProbeTests(unittest.TestCase):
    def test_pose_uses_latest_relative_coordinates_and_valid_heading(self):
        obs=np.tile(np.array([.4,0.,.7,0.,1.,1.,1.]),4)
        self.assertEqual(pose(obs),dict(a=400.,b=700.,heading=0.))
        obs[-1]=0
        with self.assertRaises(RuntimeError):pose(obs)

    def fixture(self):
        session=Session.__new__(Session)
        session.process=SimpleNamespace(pid=123)
        session.config={'owned_process':dict(pid=123,created=10.,executable=str(Path('private.exe').resolve()))}
        actor=dict(stable=True,allocated=1,type=1,handler=0x6C69D0,pool_id=49,
                   target=0x4C5E10,health=450,base=POOL+49*STRIDE)
        session.actor=lambda slot:dict(actor)
        session.active=lambda function:function()
        session.requests=[]
        session.client=SimpleNamespace(game_id=lambda:'SLUS-20984',read=lambda fields:dict(actor),
            _request=lambda payload:session.requests.append(payload) or b'')
        process=SimpleNamespace(pid=123,create_time=lambda:10.,exe=lambda:session.config['owned_process']['executable'])
        return session,actor,process

    def test_health_write_is_exactly_the_verified_actor_i16(self):
        session,actor,process=self.fixture()
        with patch('tools.probe_door_stall.psutil.Process',return_value=process):
            session.write_zombie_zero_hp(49)
        self.assertEqual(session.requests,[struct.pack('<BIH',5,actor['base']+0x540,0)])

    def test_near_lethal_health_is_bounded_and_not_player_memory(self):
        session,actor,process=self.fixture()
        with patch('tools.probe_door_stall.psutil.Process',return_value=process):
            session.write_zombie_health(49,1)
        self.assertEqual(session.requests,[struct.pack('<BIH',5,actor['base']+0x540,1)])
        with self.assertRaises(ValueError):session.write_zombie_health(49,-1)

    def test_non_zombie_and_wrong_target_are_not_written(self):
        for field,value in [('type',2),('target',0),('stable',False),('pool_id',48)]:
            session,actor,process=self.fixture();actor[field]=value
            with patch('tools.probe_door_stall.psutil.Process',return_value=process):
                with self.assertRaises(ValueError):session.write_zombie_zero_hp(49)
            self.assertEqual(session.requests,[])

    def test_reused_private_pid_and_out_of_pool_slot_are_rejected(self):
        session,actor,process=self.fixture();process.create_time=lambda:11.
        with patch('tools.probe_door_stall.psutil.Process',return_value=process):
            with self.assertRaises(RuntimeError):session.write_zombie_zero_hp(49)
        for slot in (-1,50,True):
            with self.assertRaises(ValueError):actor_fields(slot)


if __name__=='__main__':unittest.main()
