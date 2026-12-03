"""Expose target alignment derived only from the existing notebook observation."""
import hashlib
import math
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NotebookBearingEnv(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env)
        if env.action_space.n not in (5,7) or env.observation_space.shape!=(88,) or not env.interface.get('notebook_context'):
            raise ValueError('Notebook bearing requires the 88-value five/seven-action notebook interface')
        self.observation_space=spaces.Box(-np.inf,np.inf,(90,),np.float32);self.best={}
        self.interface=dict(env.interface,notebook_bearing=dict(version='target_bearing_v1',
            fields=['target_bearing_sin','target_bearing_cos'],
            source='Existing target delta and current heading; zero outside target room or without valid pose',
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))

    def convert(self,result):
        obs,*rest=result;info=rest[-1];task=info['notebook_task'];features=task['features']
        start,end=self.interface['navigation_pose_slice'];pose=np.asarray(obs[start:end])
        dx,dz=features[9:11];distance=float(info['task_distance'])
        valid=bool(pose[5] and pose[6] and features[11] and np.isfinite([dx,dz,*pose]).all() and math.hypot(dx,dz)>1e-8)
        error=(math.atan2(dx,dz)-math.atan2(float(pose[3]),float(pose[4]))+math.pi)%(2*math.pi)-math.pi if valid else None
        bearing=np.asarray([math.sin(error),math.cos(error)] if valid else [0.,0.],np.float32)
        key=(task['target_room'],*task['target'])
        if features[11]:self.best[key]=min(self.best.get(key,distance),distance)
        rest[-1]=dict(info,notebook_alignment=dict(valid=valid,heading_error_deg=error*180/math.pi if valid else None,
            target=list(task['target']),target_room=task['target_room'],target_distance=distance,target_best_distance=self.best.get(key)))
        return (np.concatenate((obs,bearing)).astype(np.float32),*rest)

    def reset(self,**kwargs):
        self.best={};return self.convert(self.env.reset(**kwargs))

    def step(self,action):return self.convert(self.env.step(action))
    def synchronize(self):return self.convert(self.env.synchronize())
