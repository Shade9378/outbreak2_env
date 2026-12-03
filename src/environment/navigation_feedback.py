"""Expose attempted actions and measured motion without choosing actions for a policy."""
from collections import deque
import hashlib
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np


FEEDBACK_FIELDS=['previous_wait','previous_forward','previous_left','previous_right','previous_interact',
    'delta_a','delta_b','elapsed_seconds','forward_no_motion','stationary_forward_seconds_div10','feedback_valid']


class NavigationFeedbackEnv(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env)
        original=env.interface
        if not original.get('pose_only') or original.get('features')!=7 or env.action_space.n!=5:
            raise ValueError('Navigation feedback requires the five-action pose-only interface')
        if original['action_catalog'].get('version')!='outbreak.navigation_door.v1':
            raise ValueError('Navigation feedback requires navigation/door action IDs')
        self.frames=env.observation_space.shape[0]//7
        self.feedback=deque(maxlen=self.frames);self.previous=None;self.stationary_forward_seconds=0.
        self.width=7+len(FEEDBACK_FIELDS)
        self.observation_space=spaces.Box(-np.inf,np.inf,(self.width*self.frames,),np.float32)
        self.interface=dict(original,features=self.width,navigation_feedback='pose_action_feedback_v1',
            navigation_pose_slice=[self.width*(self.frames-1),self.width*(self.frames-1)+7],
            navigation_feedback_slice=[self.width*(self.frames-1)+7,self.width*self.frames],
            state_schema=dict(version='outbreak.pose_action_feedback.v1',base=original['state_schema'],
                fields=original['state_schema']['fields']+FEEDBACK_FIELDS,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                motion_threshold_world_units=.5,stationary_forward_cap_seconds=60,
                meaning='forward_no_motion is an observed input outcome,not a collision classification'))

    def combine(self,obs):
        return np.concatenate([np.concatenate((pose,feedback)) for pose,feedback in
            zip(np.asarray(obs).reshape(self.frames,7),self.feedback)]).astype(np.float32)

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        self.previous=np.asarray(obs[-7:]).copy();self.stationary_forward_seconds=0.
        self.feedback.clear();self.feedback.extend(np.zeros(len(FEEDBACK_FIELDS),np.float32) for _ in range(self.frames))
        return self.combine(obs),dict(info,navigation_feedback=self.feedback[-1].tolist())

    def process(self,action,result):
        obs,reward,term,trunc,info=result
        current=np.asarray(obs[-7:]);feedback=np.zeros(len(FEEDBACK_FIELDS),np.float32)
        pose_valid=bool(self.previous is not None and self.previous[5] and current[5]
                        and np.isfinite(self.previous[:3]).all() and np.isfinite(current[:3]).all())
        elapsed=float(info.get('total_elapsed_updates',0))/30
        timing_valid=np.isfinite(elapsed) and elapsed>0
        phases=info.get('semantic_phases',info.get('execution_phases',[])) or []
        applied=any(phase.get('input_applied') is True for phase in phases)
        blocked=bool(info.get('diagnostics',{}).get('control_blocked',False))
        valid=pose_valid and timing_valid and action is not None and applied and not blocked
        if pose_valid:
            delta=(current-self.previous)[[0,2]]
            motion=np.linalg.norm((current-self.previous)[:3])*1000
            if motion>=.5:self.stationary_forward_seconds=0.
            if valid:
                feedback[int(action)]=1.;feedback[5:7]=delta;feedback[7]=elapsed;feedback[10]=1.
                if int(action)==1 and motion<.5:
                    feedback[8]=1.
                    self.stationary_forward_seconds=min(60.,self.stationary_forward_seconds+elapsed)
        feedback[9]=self.stationary_forward_seconds/10
        self.feedback.append(feedback);self.previous=current.copy()
        return self.combine(obs),reward,term,trunc,dict(info,navigation_feedback=feedback.tolist())

    def step(self,action):
        if not self.action_space.contains(action):raise ValueError('Invalid navigation action')
        return self.process(int(action),self.env.step(action))

    def synchronize(self):return self.process(None,self.env.synchronize())
