import copy
import math
from types import SimpleNamespace
import unittest
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from src.environment.notebook_bearing import NotebookBearingEnv
from tools.cleanrl_runtime import upstream_module
from tools.train_curriculum_chunk import transfer


class TargetEnv(gym.Env):
    action_space=spaces.Discrete(5)
    observation_space=spaces.Box(-np.inf,np.inf,(88,),np.float32)
    interface=dict(notebook_context=dict(features=16),navigation_pose_slice=[54,61])
    def __init__(self):self.dx=0.;self.dz=1.;self.heading=0.;self.same=True;self.target=[10,20];self.actions=[]
    def result(self):
        obs=np.zeros(88,np.float32);obs[57:61]=[math.sin(self.heading),math.cos(self.heading),1,1]
        features=[0.]*16;features[9:12]=[self.dx,self.dz,float(self.same)]
        return obs,dict(task_distance=1000*math.hypot(self.dx,self.dz),
            notebook_task=dict(features=features,target=self.target,target_room=1))
    def reset(self,**kwargs):return self.result()
    def step(self,action):
        self.actions.append(action);obs,info=self.result();return obs,7.5,False,False,info
    def synchronize(self):return self.step(None)


class NotebookBearingTests(unittest.TestCase):
    def test_cardinal_bearings_rewards_and_actions(self):
        raw=TargetEnv();env=NotebookBearingEnv(raw);self.addCleanup(env.close)
        for dx,dz,expected in ((0,1,[0,1]),(1,0,[1,0]),(-1,0,[-1,0]),(0,-1,[0,-1])):
            raw.dx=dx;raw.dz=dz;original=raw.result()[0];env.reset();obs,reward,*rest=env.step(2)
            np.testing.assert_array_equal(obs[:88],original);np.testing.assert_allclose(obs[-2:],expected,atol=1e-7)
            self.assertEqual(reward,7.5);self.assertEqual(raw.actions[-1],2)
        raw.dx=1;raw.dz=0;raw.heading=math.pi/2
        np.testing.assert_allclose(env.reset()[0][-2:],[0,1],atol=1e-7)

    def test_missing_target_room_and_per_target_best_distance(self):
        raw=TargetEnv();env=NotebookBearingEnv(raw);self.addCleanup(env.close)
        env.reset();raw.dz=.1;env.step(0)
        raw.target=[30,40];raw.dz=2.;info=env.step(0)[4]
        self.assertEqual(info['notebook_alignment']['target_best_distance'],2000)
        raw.same=False;obs,info=env.reset();np.testing.assert_array_equal(obs[-2:],[0,0])
        self.assertFalse(info['notebook_alignment']['valid'])
        self.assertIsNone(info['notebook_alignment']['target_best_distance'])

    def test_zero_padded_checkpoint_migration_preserves_old_logits(self):
        cls=upstream_module().Agent
        for width,goal in ((72,'room_entry'),(88,'notebook_pickup')):
            actor_spaces=SimpleNamespace(single_observation_space=spaces.Box(-1,1,(width,)),single_action_space=spaces.Discrete(5))
            source=cls(actor_spaces);actions=[dict(name=str(i),phases=[]) for i in range(5)]
            old=dict(action_count=5,action_catalog=dict(actions=actions))
            if width==88:old['notebook_context']=dict(features=16)
            saved=dict(interface=old,agent=source.state_dict(),optimizer=torch.optim.Adam(source.parameters()).state_dict(),
                configuration=dict(environment=dict(learning_objective=dict(task=dict(success_mode=goal)))))
            current=dict(old,notebook_context=dict(features=16),notebook_bearing=dict(version='target_bearing_v1'))
            actor_spaces.single_observation_space=spaces.Box(-1,1,(90,))
            config=dict(notebook_target_bearing=True,learning_objective=dict(task=dict(success_mode='notebook_pickup')))
            result=transfer(saved,config,current,actor_spaces,'hash');expanded=cls(actor_spaces);expanded.load_state_dict(result['agent'])
            observations=torch.randn(12,width);extra=torch.randn(12,90-width)
            self.assertTrue(torch.allclose(source.actor(observations),expanded.actor(torch.cat((observations,extra),1)),atol=1e-6))
            self.assertTrue(torch.equal(result['agent']['actor.0.weight'][:,:width],saved['agent']['actor.0.weight']))
            self.assertTrue(torch.equal(result['agent']['actor.0.weight'][:,width:],torch.zeros(64,90-width)))
            invalid=copy.deepcopy(config);invalid['notebook_target_bearing']=False
            with self.assertRaisesRegex(ValueError,'Unrequested'):transfer(saved,invalid,current,actor_spaces,'hash')
            if width==88:
                invalid=copy.deepcopy(config);invalid['learning_objective']['gamma']=.1
                with self.assertRaisesRegex(ValueError,'Changed reward'):transfer(saved,invalid,current,actor_spaces,'hash')


if __name__=='__main__':unittest.main()
