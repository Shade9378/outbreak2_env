"""Restricted actions and pose-only observations for navigation controls."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from src.environment.cleanrl_adapter import CleanRLObservationEnv


class MovementOnlyActionEnv(gym.ActionWrapper):
    def __init__(self,env):
        super().__init__(env)
        original=env.get_wrapper_attr('catalog');self.indices=tuple(range(9))
        self.action_space=spaces.Discrete(len(self.indices))
        self.catalog=dict(original,version='outbreak.movement.v1',source_sha256=original['sha256'],
            source_indices=list(self.indices),actions=[original['actions'][i] for i in self.indices])
        self.catalog.pop('sha256')
        self.catalog['sha256']=hashlib.sha256(json.dumps(self.catalog,sort_keys=True).encode()).hexdigest()

    def action(self,action):
        if not self.action_space.contains(action):raise ValueError('Invalid movement action')
        return np.int64(self.indices[int(action)])

    def synchronize(self):return self.env.synchronize()


class PoseOnlyObservationEnv(CleanRLObservationEnv):
    def __init__(self,env,description,history=4):
        super().__init__(env,description,mode='state',history=history,encoder='legacy')
        self.origin=None;self.history=deque(maxlen=history)
        schema=dict(version='outbreak.pose.v1',fields=['relative_a','relative_height','relative_b',
            'heading_sin','heading_cos','position_valid','heading_valid'],
            coordinate_scale=1000,origin='valid reset position; preserved during synchronization',
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        self.interface.update(features=7,state_schema=schema,encoder='legacy',pose_only=True)
        self.observation_space=spaces.Box(-np.inf,np.inf,(7*history,),np.float32)

    def reset(self,**kwargs):
        self.origin=None
        return super().reset(**kwargs)

    def observation(self,obs,fresh=False):
        if fresh:self.history.clear()
        player=np.asarray(obs['player']);valid=np.asarray(obs['player_valid'])
        position=player[:3].astype(np.float64)*10000
        position_valid=bool(np.all(valid[:3]) and np.isfinite(position).all())
        heading_valid=bool(valid[5] and np.isfinite(player[5]))
        if self.origin is None:
            if not position_valid:raise RuntimeError('Pose-only reset position unavailable')
            self.origin=position.copy()
        xyz=(position-self.origin)/1000 if position_valid else np.zeros(3)
        angle=float(player[5])*math.pi if heading_valid else 0.
        row=np.asarray([*xyz,math.sin(angle) if heading_valid else 0.,math.cos(angle) if heading_valid else 0.,
            float(position_valid),float(heading_valid)],np.float32)
        if not self.history:
            for _ in range(self.history.maxlen):self.history.append(row.copy())
        else:self.history.append(row)
        return np.concatenate(self.history)
