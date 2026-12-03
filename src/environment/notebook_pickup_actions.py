"""Keep the learned five input choices until notebook acquisition is mastered."""
import hashlib
import json
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NotebookPickupActionEnv(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env)
        if env.action_space.n!=7:raise ValueError('Pickup restriction requires the seven-action notebook interface')
        original=env.interface['action_catalog']
        self.catalog=dict(original,version='outbreak.notebook_pickup_actions.v1',actions=original['actions'][:5],source_sha256=original['sha256'])
        self.catalog.pop('sha256');self.catalog['sha256']=hashlib.sha256(json.dumps(self.catalog,sort_keys=True).encode()).hexdigest()
        self.action_space=spaces.Discrete(5)
        self.interface=dict(env.interface,action_count=5,action_catalog=self.catalog,notebook_pickup_actions='navigation_interact_only_v1')

    def step(self,action):
        if not self.action_space.contains(action):raise ValueError('Invalid pickup-stage action')
        return self.env.step(np.int64(action))

    def synchronize(self):return self.env.synchronize()
