import json
from pathlib import Path
import tempfile
import unittest
from tools.bounded_log import BoundedLog
from tools.bounded_log import diagnostic_event


class BoundedLogTests(unittest.TestCase):
    def test_notebook_audit_keeps_target_ownership_and_pressed_recipe(self):
        row=dict(kind='policy_step',navigation_pose_before=[0]*7,info=dict(
            notebook_task=dict(target=[1,2],target_room=1,milestones=['restaurant_entry'],features=[0]*16),
            diagnostics=dict(notebook_gate=dict(valid=True,notebook_owned=False,joseph_event=False)),
            semantic_phases=[dict(action=[0,1,0,0,0,0,0,0,0],reason='recipe',input_applied=True)]))
        compact=diagnostic_event(row)
        self.assertEqual(compact['navigation_pose_before'],[0]*7)
        self.assertEqual(compact['info']['notebook_task']['target'],[1,2])
        self.assertNotIn('features',compact['info']['notebook_task'])
        self.assertFalse(compact['info']['notebook_state']['notebook_owned'])
        self.assertEqual(compact['info']['execution_phases'][0]['reason'],'recipe')

    def test_compact_log_keeps_requested_and_realized_semantic_input_timing(self):
        phase=dict(updates=4,elapsed_updates=8,input_applied=True,input_hold_updates=6,
                   pre_input_elapsed_updates=1,input_clock='game_counter',action=[3]*9)
        row=diagnostic_event(dict(kind='policy_step',info=dict(semantic_phases=[phase],
            diagnostics=dict(large='x'*10000))))
        saved=row['info']['execution_phases'][0]
        self.assertEqual(saved['updates'],4);self.assertEqual(saved['input_hold_updates'],6)
        self.assertEqual(saved['elapsed_updates'],8);self.assertEqual(saved['action'],[3]*9)
        self.assertNotIn('diagnostics',row['info'])

    def test_compact_log_preserves_health_and_virus_without_full_diagnostics(self):
        row=dict(kind='policy_step',info=dict(diagnostics=dict(player_health=300,player_virus_raw=100800,player_virus_percent=50.,large='x'*10000)))
        compact=diagnostic_event(row)
        self.assertEqual(compact['info']['player_health'],300)
        self.assertEqual(compact['info']['player_virus_raw'],100800)
        self.assertEqual(compact['info']['player_virus_percent'],50.)
        self.assertNotIn('diagnostics',compact['info'])
    def test_rotation_bounds_disk_and_keeps_complete_recent_records(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'steps.jsonl';log=BoundedLog(path,30,2)
            for number in range(100):log.write(json.dumps(dict(n=number))+'\n')
            log.flush();log.close()
            files=list(Path(temp).iterdir())
            self.assertEqual(len(files),3)
            self.assertLessEqual(sum(p.stat().st_size for p in files),90)
            self.assertEqual(log.retained_bytes,sum(p.stat().st_size for p in files))
            recent=[json.loads(row) for row in path.read_text().splitlines()]
            self.assertEqual(recent[-1]['n'],99)
            for p in files:
                for row in p.read_text().splitlines():json.loads(row)

    def test_oversized_record_does_not_write_over_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            log=BoundedLog(Path(temp)/'log',10,1)
            with self.assertRaisesRegex(ValueError,'record exceeds'):log.write('x'*11)
            log.close();self.assertEqual(log.retained_bytes,0)
