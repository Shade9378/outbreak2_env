import unittest
from unittest.mock import patch
import numpy as np
from gymnasium import spaces
from src.environment.outbreak_env import OutbreakEnv,Snapshot
from src.environment.semantic_actions import SemanticActionEnv,EXECUTION,recipes
from tests.test_outbreak_env import FakeBackend


class LoadingBackend(FakeBackend):
    action_space=spaces.MultiDiscrete([9]+[2]*8)
    observation_shapes=dict(player=(6,),player_valid=(6,))
    def __init__(self,*,moving=False,unlocked=True,until=200,motion=6):
        super().__init__();self.started=False;self.moving=moving;self.unlocked=unlocked;self.until=until;self.motion=motion;self.commands=[]
    def apply(self,action):
        self.started|=bool(action[0]);self.commands.append(action.copy());super().apply(action)
    def snapshot(self,**kwargs):
        loading=self.started and self.tick<self.until
        player=np.array([self.tick if self.moving else 1,2,3,0,0,0],np.float32)
        d=dict(room=3,player_action=[1,self.motion,2] if loading else [1,0,11],player_action_valid=True,
            ui=dict(valid=True,active=False),control_blocked=False,notebook_gate=dict(valid=True,gate_solved=self.unlocked),
            door_interaction=dict(coherent=True,variant=2,mode=1))
        return Snapshot(dict(player=player,player_valid=np.ones(6,np.float32)),self.tick,diagnostics=d)


class ZooLoadingWaitTests(unittest.TestCase):
    def test_interaction_waits_for_stationary_idle_gate_arrival_without_tap(self):
        class IdleLoading(LoadingBackend):
            def __init__(self,relocate=False,**kwargs):super().__init__(**kwargs);self.started=True;self.relocate=relocate
            def snapshot(self,**kwargs):
                snapshot=super().snapshot(**kwargs)
                snapshot.diagnostics['player_action']=[1,0,10]
                snapshot.diagnostics['room']=3 if self.tick<self.until else 4
                if self.relocate and self.tick:snapshot.observation['player'][0]+=10
                return snapshot
        action=next(i for i,r in enumerate(recipes()) if r['name']=='interact_confirm_attempt')
        for options in ({},dict(relocate=True),dict(moving=True),dict(unlocked=False)):
            with self.subTest(options=options),patch.dict(EXECUTION,busy_wait_timeout_seconds=.02):
                backend=IdleLoading(until=10000,**options)
                env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
                self.addCleanup(env.close);env.reset()
                if options.get('moving') or options.get('unlocked') is False:
                    with self.assertRaisesRegex(TimeoutError,'animation did not settle'):env.step(action)
                else:
                    *_,info=env.step(action)
                    self.assertTrue(info['zoo_gate_idle_loading_wait'])
                    self.assertEqual(info['diagnostics']['room'],4)
                    self.assertEqual(env.unwrapped.transition_timeout,30)
                self.assertTrue(all(not command.any() for command in backend.commands))
        with patch.dict(EXECUTION,busy_wait_timeout_seconds=.02):
            backend=IdleLoading(until=10**9)
            raw=OutbreakEnv(backend,reward_mode='zero',poll_interval=0,transition_timeout=.002)
            env=SemanticActionEnv(raw);self.addCleanup(env.close);env.reset()
            _,_,_,truncated,info=env.step(action)
            self.assertTrue(truncated)
            self.assertTrue(info['zoo_gate_idle_loading_wait'])
            self.assertEqual(raw.transition_timeout,.002)
            self.assertTrue(all(not command.any() for command in backend.commands))

    def test_stationary_loading_waits_without_sending_navigation(self):
        for motion in (6,2):
            with self.subTest(motion=motion):
                backend=LoadingBackend(motion=motion);raw=OutbreakEnv(backend,reward_mode='zero',poll_interval=0)
                env=SemanticActionEnv(raw);self.addCleanup(env.close);env.reset()
                *_,info=env.step(np.int64(1))
                self.assertTrue(info['zoo_gate_loading_wait']);self.assertGreater(info['traversal_wait_updates'],64)
                self.assertEqual(info['diagnostics']['player_action'],[1,0,11])
                self.assertTrue(all(not command.any() for command in backend.commands[1:]))
                self.assertEqual(raw.transition_timeout,30)
    def test_moving_or_unqualified_animation_still_fails_closed(self):
        for options in (dict(moving=True),dict(unlocked=False)):
            with self.subTest(options=options):
                env=SemanticActionEnv(OutbreakEnv(LoadingBackend(**options),reward_mode='zero',poll_interval=0))
                self.addCleanup(env.close);env.reset()
                with self.assertRaisesRegex(RuntimeError,'Movement remained active'):env.step(np.int64(1))
    def test_loading_cannot_bypass_the_existing_transition_timeout(self):
        backend=LoadingBackend(until=10**9)
        raw=OutbreakEnv(backend,reward_mode='zero',poll_interval=0,transition_timeout=.005)
        env=SemanticActionEnv(raw);self.addCleanup(env.close);env.reset()
        _,_,_,truncated,info=env.step(np.int64(1))
        self.assertTrue(truncated);self.assertEqual(raw.transition_timeout,.005)
        self.assertTrue(info['zoo_gate_loading_wait'])


if __name__=='__main__':unittest.main()
