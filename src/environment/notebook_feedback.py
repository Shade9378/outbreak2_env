"""Keep the verified five navigation feedback channels for expanded prompt actions."""
import hashlib
from pathlib import Path
from gymnasium import spaces
from src.environment.navigation_feedback import NavigationFeedbackEnv


class NotebookFeedbackEnv(NavigationFeedbackEnv):
    def __init__(self,env):
        original=env.interface;action_space=env.action_space
        if action_space.n!=7 or original['action_catalog'].get('version')!='outbreak.navigation_prompt.v1':
            raise ValueError('Notebook feedback requires the expanded prompt action catalog')
        try:
            env.interface=dict(original,action_catalog=dict(original['action_catalog'],version='outbreak.navigation_door.v1'))
            env.action_space=spaces.Discrete(5)
            super().__init__(env)
        finally:env.interface=original;env.action_space=action_space
        self.interface.update(action_catalog=original['action_catalog'],action_count=7,
            notebook_feedback_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def process(self,action,result):
        return super().process(action if action is not None and int(action)<5 else None,result)
