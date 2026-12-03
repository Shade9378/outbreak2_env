"""Action-dependent plumbing task, not an Outbreak simulator."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class SyntheticEnv(gym.Env):
    synthetic=True
    updates_per_action=4
    def __init__(self,mode='tank',horizon=64,raw_menu_buttons=False,exclude_raw_pause=False):
        self.mode=mode;self.horizon=horizon;self.count=0;self.closed=False;self.backend=self
        buttons=(9 if exclude_raw_pause else 10) if raw_menu_buttons else 8
        self.action_space=spaces.MultiDiscrete([9]+[2]*buttons) if mode=='tank' else spaces.Box(np.array([-1,-1]+[0]*buttons,np.float32),np.ones(2+buttons,np.float32))
        self.observation_space=spaces.Dict({'toy':spaces.Box(0,1,(2,),np.float32)})
        self.description=dict(version='synthetic.v2',shapes={'toy':[2]})
    def observation(self):return {'toy':np.array([1,min(self.count/self.horizon,1)],np.float32)}
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.count=0
        return self.observation(),dict(diagnostics={'control_blocked':False})
    def step(self,action):
        if not self.action_space.contains(action):raise ValueError('Synthetic action mismatch')
        self.count+=self.updates_per_action
        reward=float(1 if action[0]==1 else -.1) if self.mode=='tank' else float(1-np.square(action[:2]-[.5,-.2]).mean())
        done=self.count>=self.horizon
        return self.observation(),reward,done,False,dict(success=False,failure=False,total_elapsed_updates=self.updates_per_action,
            diagnostics={'synthetic':True,'terminal_signals_verified':False})
    def synchronize(self):return self.observation(),0.,False,False,dict(total_elapsed_updates=0,neutral_gap=True)
    def release(self):pass
    def set_extra_buttons(self,buttons):pass
    def close(self):self.closed=True
