import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from elephant_window_probe import capture, candidate_endpoints


class ProbeTests(unittest.TestCase):
    def test_rotated_translated_segment(self):

        m=[0,0,-1,0, 0,1,0,0, 1,0,0,0, 8000,150,7200,1]
        r=candidate_endpoints(m)
        self.assertEqual(r['start_xyz'],[8100,150,7200])
        self.assertEqual(r['end_xyz'],[7900,150,7200])
        self.assertIsNone(candidate_endpoints([float('nan')]*16))

    def test_nonmatching_actor_never_reads(self):
        class Pine:
            def snapshot(self,fields): raise AssertionError('unexpected read')
        self.assertEqual(capture(Pine(),{}),[])

    def sample(self):
        row={}
        for k,v in dict(allocated=1,type=32,behavior_handler=0x61F210,
                        action_category=5,action_id=3,action_phase=1).items():
            row['enemy_49_'+k]=row['enemy_49_'+k+'_start']=v
        return row

    def test_bad_pointer_stops_following(self):
        class Pine:
            def snapshot(self,fields): return dict(model=0,frame=10)
        r=capture(Pine(),self.sample())
        self.assertEqual(r[0]['status'],'invalid model pointer')

    def test_changed_identity_drops_candidate(self):
        class Pine:
            n=0
            def snapshot(self,fields):
                self.n+=1
                if self.n==1:return dict(model=0x900000,frame=10)
                if self.n==2:return dict(matrix_pointer=0x910000)
                result={name:0 for name,_,_,_ in fields}
                result.update(model_end=0x900000,matrix_pointer_end=0x910000,
                              allocated=1,type=31,behavior_handler=0x61F210,
                              action_category=5,action_id=3,phase=1,frame_end=10)
                return result
        r=capture(Pine(),self.sample())[0]
        self.assertFalse(r['guards_stable'])
        self.assertIsNone(r['candidate_segment'])


if __name__=='__main__':unittest.main()
