import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from enemy_collision_probe import center, capture, processing_state


class CollisionTests(unittest.TestCase):
    def test_states_are_processing_not_damage(self):
        self.assertEqual(processing_state(1,0,14,32),'Delayed')
        self.assertEqual(processing_state(1,2,0,32),'Suppressed')
        self.assertEqual(processing_state(1,1,0,32),'Removal requested')
        self.assertEqual(processing_state(1,0,0,0),'Expiry pending')
        self.assertIn('damage unknown',processing_state(1,0,0,255))
        self.assertEqual(processing_state(0,0,0,255),'Registration inactive')

    def test_center_rotates_local_offset(self):
        matrix=[0,0,-1,0,0,1,0,0,1,0,0,0,100,200,300,1]
        self.assertEqual(center(matrix,(0,0,30)),[130,200,300])
        self.assertIsNone(center([float('nan')]*16,(0,0,0)))

    def test_no_relevant_actor_no_reads(self):
        class Pine:
            def snapshot(self,fields):raise AssertionError('unexpected read')
        self.assertEqual(capture(Pine(),{}),[])

    def test_matched_record_and_reused_owner_guard(self):
        sample=dict(enemy_0_allocated=1,enemy_0_allocated_start=1,enemy_0_pool_id=0,
                    enemy_0_type=1,enemy_0_type_start=1,enemy_0_behavior_handler=0x6C69D0,
                    enemy_0_behavior_handler_start=0x6C69D0)
        class Pine:
            changed=False
            def snapshot(self,fields):
                matrix=[1,0,0,0,0,1,0,0,0,0,1,0,10,20,30,1]
                values=dict(o0=0x44DE90,d0=0x770510,s0=0xFF005301,model=0x900000,
                            matrix=0x910000,owner=0x44DE90,definition=0x770510,
                            state=0xFF005301,allocated=1,kind=1,callback=0x6C69D0,
                            action_start=0x010A02,action_end=0x010A02,gate=0)
                values.update({f'm{i}':v for i,v in enumerate(matrix)})
                if self.changed:values['owner']=0x44EC40
                return {name:values.get(name,0) for name,_,_,_ in fields}
        pine=Pine();row=capture(pine,sample)[0]
        self.assertTrue(row['guards_stable']);self.assertEqual(row['center_xyz'],[10,20,30])
        self.assertIsNone(row['damage_active'])
        pine.changed=True;row=capture(pine,sample)[0]
        self.assertFalse(row['guards_stable']);self.assertIsNone(row['center_xyz'])


if __name__=='__main__':unittest.main()
