"""Minimal tank navigation and contextual door-interaction attempts."""
import hashlib
import json
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NavigationDoorActionEnv(gym.ActionWrapper):
    def __init__(self,env):
        super().__init__(env)
        original=env.get_wrapper_attr('catalog');self.indices=(0,5,3,4,9)
        self.action_space=spaces.Discrete(len(self.indices))
        self.catalog=dict(original,version='outbreak.navigation_door.v1',source_sha256=original['sha256'],
            source_indices=list(self.indices),actions=[original['actions'][i] for i in self.indices],
            interaction='Contextual Cross attempt; opening or crossing a door is not guaranteed')
        self.catalog.pop('sha256')
        self.catalog['sha256']=hashlib.sha256(json.dumps(self.catalog,sort_keys=True).encode()).hexdigest()

    def action(self,action):
        if not self.action_space.contains(action):raise ValueError('Invalid navigation/door action')
        return np.int64(self.indices[int(action)])

    def synchronize(self):return self.env.synchronize()
