"""Milestone rewards cannot be farmed by reopening doors or documents."""
import json
from pathlib import Path
import unittest
import numpy as np
from tests.test_learning_fixes import DictionaryEnv
from src.environment.notebook_gate import NotebookGateObjective


class NotebookGateTests(unittest.TestCase):
    def fixture(self,task_name='notebook_gate'):
        raw=DictionaryEnv();raw.state['doors']=np.zeros((16,7),np.float32);raw.state['door_valid']=np.ones((16,7),np.float32)
        self.room=3;self.owned=False;self.page=None;self.visible=False;self.solved=False;self.blocked=False
        def info():return dict(total_elapsed_updates=12,failure=False,diagnostics=dict(room=self.room,
            control_blocked=self.blocked,ui=dict(valid=True,active=self.visible),notebook_gate=dict(valid=True,
            notebook_owned=self.owned,joseph_event=self.owned,document_visible=self.visible,page=self.page,document_id=2,page_count=3,
            gate_solved=self.solved)))
        raw.reset=lambda **kwargs:(raw.state,info())
        raw.step=lambda action:(raw.state,0.,False,False,info())
        task=json.loads(Path('data/tasks',task_name+'.json').read_text())
        env=NotebookGateObjective(raw,dict(task=task,gamma=.995,reward_scale=100));env.reset()
        return raw,env

    def test_pickup_stage_terminates_without_reading_or_gate_interaction(self):
        _,env=self.fixture('notebook_pickup');self.room=1;env.step(4)
        self.owned=True;self.visible=True;self.page=0
        _,reward,term,trunc,info=env.step(4)
        self.assertTrue(term);self.assertFalse(trunc);self.assertTrue(info['task_success'])
        self.assertNotIn('notebook_read_exit',info['notebook_task']['milestones'])
        self.assertEqual(info['reward_terms']['base'],1.0);self.assertGreater(reward,0)
        self.assertEqual(env.step(4)[4]['reward_terms']['base'],0)

    def test_zoo_stage_does_not_terminate_on_unlock_alone(self):
        _,env=self.fixture('notebook_zoo_entry');self.room=1;env.step(4);self.owned=True;env.step(4)
        self.visible=True
        for page in (0,1,2):self.page=page;env.step(5)
        self.visible=False;env.step(6);self.room=3;env.step(4);self.solved=True
        self.assertFalse(env.step(4)[4]['task_success'])
        self.room=4;self.blocked=True
        self.assertFalse(env.step(4)[4]['task_success'])
        self.blocked=False;result=env.step(4)
        self.assertTrue(result[2]);self.assertIn('zoo_entry',result[4]['notebook_task']['milestones'])

    def test_restaurant_backdoor_is_not_the_outdoor_zoo_gate(self):
        _,env=self.fixture('notebook_zoo_entry');self.room=1;env.step(4);self.owned=True;env.step(4)
        self.visible=True
        for page in (0,1,2):self.page=page;env.step(5)
        self.visible=False;env.step(6);self.room=3;env.step(4);self.solved=True;env.step(4)
        self.room=1;env.step(4);self.room=4
        self.assertFalse(env.step(4)[4]['task_success'])

    def test_final_stage_requires_read_exit_and_rejects_wrong_arrival(self):
        _,env=self.fixture('notebook_zoo_entry');self.room=1;env.step(4);self.owned=True;env.step(4)
        self.assertEqual(env.target(1),(env.task['notebook'],1))
        self.room=3;env.step(4);self.solved=True;env.step(4);self.room=4
        self.assertFalse(env.step(4)[4]['task_success'])
        _,env=self.fixture('notebook_zoo_entry');self.room=1;env.step(4);self.owned=True;env.step(4)
        self.visible=True
        for page in (0,1,2):self.page=page;env.step(5)
        self.visible=False;env.step(6);self.room=3;env.step(4);self.solved=True;env.step(4)
        self.assertEqual(env.target(3),(env.task['gate_entry'],3))
        self.room=2
        with self.assertRaisesRegex(RuntimeError,'validated scope'):env.step(4)

    def acquire_and_read(self,env):
        self.room=1;env.step(4);self.owned=True;env.step(4);self.visible=True
        for page in (0,1,2):self.page=page;env.step(5)
        self.visible=False;env.step(6)

    def test_exit_learning_handoff_preserves_reward_baseline_and_real_pickup(self):
        _,env=self.fixture('notebook_restaurant_exit')
        with self.assertRaisesRegex(RuntimeError,'genuine same-episode'):env.begin_exit_learning(env.step(0)[4])
        self.acquire_and_read(env);info=env.step(0)[4];baseline=env.previous;milestones=set(env.seen)
        self.assertGreater(env.steps,0);handoff=env.begin_exit_learning(info)
        self.assertEqual(env.steps,0);self.assertEqual(env.previous,baseline);self.assertEqual(env.seen,milestones)
        self.assertEqual(handoff['exit_learning_handoff']['potential_preserved'],baseline)
        result=env.step(0);self.assertLessEqual(result[1],0);self.assertEqual(result[4]['reward_terms']['base'],0)
        self.owned=False
        with self.assertRaisesRegex(RuntimeError,'lost notebook'):env.begin_exit_learning(env.step(0)[4])

    def test_exit_stage_early_exit_never_rewards_or_terminates(self):
        _,env=self.fixture('notebook_restaurant_exit')
        self.assertFalse(env.step(0)[4]['task_success'])
        for _ in range(3):
            self.room=1;env.step(4);self.room=3
            _,reward,term,_,info=env.step(4)
            self.assertFalse(term);self.assertFalse(info['task_success'])
            self.assertNotIn('returned_outside',info['notebook_task']['milestones'])
            self.assertEqual(info['reward_terms']['base'],0)
            self.assertLessEqual(reward,0)

    def test_exit_stage_pickup_read_crossing_rewards_once(self):
        _,env=self.fixture('notebook_restaurant_exit');self.acquire_and_read(env)
        self.assertEqual(env.target(1),(env.task['exit'],1))
        self.room=3;self.blocked=True
        self.assertFalse(env.step(4)[4]['task_success'])
        self.blocked=False;result=env.step(0)
        self.assertTrue(result[2]);self.assertTrue(result[4]['task_success'])
        self.assertEqual(result[4]['reward_terms']['base'],1.)
        self.assertEqual(result[4]['notebook_task']['new_milestones'],['returned_outside'])
        for room in (1,3,1,3):
            self.room=room;self.assertEqual(env.step(4)[4]['reward_terms']['base'],0)

    def test_exit_stage_reset_does_not_reuse_notebook_or_exit_latches(self):
        _,env=self.fixture('notebook_restaurant_exit');self.acquire_and_read(env);self.room=3;env.step(4)
        self.owned=False;env.reset();self.room=1;env.step(4);self.room=3
        self.assertEqual(env.step(4)[4]['reward_terms']['base'],0)
        self.assertNotIn('returned_outside',env.seen)
        self.acquire_and_read(env);self.room=3
        self.assertEqual(env.step(4)[4]['reward_terms']['base'],1.)

    def test_exit_stage_stale_pickup_flag_cannot_reward_exit(self):
        _,env=self.fixture('notebook_restaurant_exit');self.acquire_and_read(env)
        self.owned=False;self.room=3
        self.assertFalse(env.step(4)[4]['task_success'])
        self.owned=True
        self.assertFalse(env.step(4)[4]['task_success'])
        self.room=1;env.step(4);self.room=3
        self.assertTrue(env.step(4)[4]['task_success'])

    def test_exit_stage_keeps_notebook_target_until_read_exit(self):
        _,env=self.fixture('notebook_restaurant_exit');self.room=1;env.step(4);self.owned=True;env.step(4)
        self.assertEqual(env.target(1),(env.task['notebook'],1))
        self.room=3
        self.assertFalse(env.step(4)[4]['task_success'])
        self.assertNotIn('returned_outside',env.seen)

    def test_exit_stage_cannot_reward_a_fake_pickup_seen_only_outside(self):
        _,env=self.fixture('notebook_restaurant_exit');self.room=1;env.step(4);self.room=3;self.owned=True
        info=env.step(4)[4]
        self.assertNotIn('notebook_acquired',info['notebook_task']['milestones'])
        self.assertFalse(info['task_success'])

    def test_reopening_door_only_rewards_once_and_reset_rearms(self):
        raw,env=self.fixture();raw.state['doors'][0,5]=1
        first=env.step(4)[4];self.assertEqual(first['notebook_task']['new_milestones'],['restaurant_door'])
        for _ in range(5):self.assertEqual(env.step(4)[4]['reward_terms']['base'],0)
        env.reset();self.assertEqual(env.step(4)[4]['notebook_task']['new_milestones'],['restaurant_door'])

    def test_pickup_and_early_exit_do_not_count_as_reading(self):
        _,env=self.fixture();self.room=1;env.step(4);self.owned=True;env.step(4)
        self.visible=True;self.page=0;env.step(5);self.visible=False
        row=env.step(6)[4];self.assertNotIn('notebook_read_exit',row['notebook_task']['milestones'])
        self.room=3;self.solved=True
        self.assertFalse(env.step(4)[4]['task_success'])

    def test_ordered_flow_final_page_exit_then_gate_and_no_duplicates(self):
        _,env=self.fixture();self.room=1;env.step(4);self.owned=True;env.step(4)
        self.visible=True
        for page in (0,1,2):self.page=page;env.step(5)
        self.visible=False
        self.assertIn('notebook_read_exit',env.step(6)[4]['notebook_task']['new_milestones'])
        self.room=3;env.step(4);self.solved=True;self.visible=True
        self.assertFalse(env.step(4)[4]['task_success'])
        self.visible=False;result=env.step(4)
        self.assertTrue(result[2]);self.assertTrue(result[4]['task_success'])
        self.assertEqual(result[4]['notebook_task']['new_milestones'],['gate_interaction'])
        self.assertEqual(env.step(4)[4]['reward_terms']['base'],0)

    def test_unchanged_ui_has_a_stop_guard(self):
        _,env=self.fixture();self.visible=True;self.page=0
        with self.assertRaisesRegex(RuntimeError,'UI softlock guard'):
            for _ in range(122):env.step(0)


if __name__=='__main__':unittest.main()
