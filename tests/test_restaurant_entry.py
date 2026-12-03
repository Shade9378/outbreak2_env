"""Strict entry success cannot be earned through proximity or traversal animation."""
import unittest
from src.environment.learning_objective import LearningObjective
from tests.test_learning_fixes import DictionaryEnv


class RestaurantEntryTests(unittest.TestCase):
    def environment(self):
        raw=DictionaryEnv()
        env=LearningObjective(raw,dict(gamma=.995,potential_scale=.5,reward_scale=100,
            navigation_reward='distance_cost_potential_v2',task=dict(kind='reach_location',
                room='0400300',success_room='0400100',success_mode='room_entry',
                position=[4000.,0.],radius=180,horizon=512,distance_scale=4000)))
        env.reset()
        return raw,env

    def transition(self,raw,env,room,blocked=False,failure=False):
        raw.state['player'][0]=.4
        raw.state['room'][:]=[.04,room/1000,0]
        raw.step=lambda action:(raw.state,0.,False,False,dict(total_elapsed_updates=12,
            failure=failure,diagnostics=dict(control_blocked=blocked)))
        return env.step(0)

    def test_near_door_does_not_terminate(self):
        raw,env=self.environment()
        _,_,terminated,_,info=self.transition(raw,env,3)
        self.assertFalse(terminated)
        self.assertFalse(info['task_success'])
        self.assertEqual(info['reward_terms']['base'],0.)

    def test_target_room_after_traversal_succeeds(self):
        raw,env=self.environment()
        self.assertFalse(self.transition(raw,env,1,blocked=True)[4]['task_success'])
        _,_,terminated,_,info=self.transition(raw,env,1)
        self.assertTrue(terminated)
        self.assertTrue(info['task_success'])
        self.assertEqual(info['reward_terms']['base'],1.)

    def test_other_room_invalid_room_and_failure_do_not_succeed(self):
        for room,failure,valid in [(2,False,True),(1,True,True),(1,False,False)]:
            raw,env=self.environment();raw.state['room_valid'][0]=valid
            self.assertFalse(self.transition(raw,env,room,failure=failure)[4]['task_success'])


if __name__=='__main__':unittest.main()
