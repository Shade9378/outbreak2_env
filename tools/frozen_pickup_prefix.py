"""Frozen learned pickup followed by verified read/exit, excluded from PPO."""
import hashlib
import time
from types import SimpleNamespace
import numpy as np
import torch
from gymnasium import spaces
from tools.bounded_log import BoundedLog
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module,json_default
import json


def policy_digest(policy):
    return hashlib.sha256(b''.join(value.detach().cpu().contiguous().numpy().tobytes() for value in policy.state_dict().values())).hexdigest()


def load_pickup_policy(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    interface=checkpoint['interface']
    if checkpoint['format']!='outbreak.cleanrl.v1' or interface['action_count']!=5 or checkpoint['agent']['actor.0.weight'].shape[1]!=90:
        raise ValueError('Frozen prefix requires a ninety-input five-action pickup policy')
    if checkpoint['configuration']['environment']['learning_objective']['task'].get('success_mode')!='notebook_pickup':raise ValueError('Frozen prefix source must be pickup goal')
    boundary=SimpleNamespace(single_observation_space=spaces.Box(-np.inf,np.inf,(90,),np.float32),single_action_space=spaces.Discrete(5))
    policy=make_agent(upstream_module().Agent,boundary,interface);policy.load_state_dict(checkpoint['agent']);policy.eval();policy.requires_grad_(False)
    return policy,interface


class FrozenPickupPrefix:
    def __init__(self,env,policy,source_interface,source_sha256,log_path,*,seed,stop_requested=lambda:False,max_steps=768,max_attempts=5,max_seconds=180,observer=None):
        if env.interface.get('learning_objective',{}).get('task',{}).get('success_mode')!='restaurant_exit':raise ValueError('Prefix learning requires restaurant-exit objective')
        if env.observation_space.shape!=(90,) or env.action_space.n!=7:raise ValueError('Prefix requires ninety-input seven-action exit environment')
        if source_interface['action_catalog']['actions']!=env.interface['action_catalog']['actions'][:5]:raise ValueError('Frozen pickup action recipes differ')
        self.env=env;self.policy=policy;self.policy.eval();self.policy.requires_grad_(False)
        self.initial_policy_digest=policy_digest(policy);self.generator=torch.Generator(device='cpu');self.generator.manual_seed(seed)
        self.stop_requested=stop_requested;self.max_steps=max_steps;self.max_attempts=max_attempts;self.max_seconds=max_seconds
        self.observer=observer
        self.interface=dict(env.interface,frozen_pickup_prefix=dict(version='same_episode_frozen_pickup_read_v1',source_sha256=source_sha256,
            source_actions=5,training_scope='Exit actions only after same-episode pickup/read',read_handler='bounded existing confirm/read/close/settle handlers',
            prefix_rewards_in_ppo=False,horizon_rebased_at_handoff=True,potential_baseline_preserved=True))
        self.log=BoundedLog(log_path,1024**2,1);self.closed=False;self.ready=False;self.last_summary=None;self.prefix_resets=0
    def __getattr__(self,name):return getattr(self.env,name)
    def emit(self,row):self.log.write(json.dumps(dict(row,eligible_for_ppo=False),default=json_default)+'\n');self.log.flush()
    def frozen(self):
        if policy_digest(self.policy)!=self.initial_policy_digest or any(p.requires_grad or p.grad is not None for p in self.policy.parameters()):
            raise RuntimeError('Frozen pickup policy was modified or acquired gradients')
    def reset(self,seed=None,options=None):
        self.ready=False;self.prefix_resets+=1;started=time.monotonic();total_steps=0;total_updates=0.;rewards=0.
        for attempt in range(1,self.max_attempts+1):
            self.frozen();obs,info=self.env.reset(seed=seed,options=options)
            state=info.get('diagnostics',{}).get('notebook_gate',{})
            if state.get('notebook_owned'):raise RuntimeError('Prefix reset already owns notebook')
            attempt_steps=0
            def check():
                if self.stop_requested():raise KeyboardInterrupt()
                if time.monotonic()-started>self.max_seconds:raise TimeoutError('Frozen prefix wall budget')
            def step(action,probabilities=None,phase='ui'):
                nonlocal obs,info,total_steps,total_updates,rewards,attempt_steps
                check();before=np.asarray(obs,np.float32).copy() if self.observer else None
                obs,reward,term,trunc,info=self.env.step(np.int64(action))
                if self.observer:
                    target=np.zeros(7,np.float32)
                    if probabilities is None:target[action]=1.
                    else:target[:len(probabilities)]=probabilities.detach().cpu().numpy()
                    self.observer(before,target,phase)
                total_steps+=1;attempt_steps+=1;rewards+=float(reward);total_updates+=float(info.get('total_elapsed_updates',0))
                if info.get('diagnostics',{}).get('player_health')!=2000:raise RuntimeError('Damage during frozen prefix')
                return bool(term or trunc)
            acquired=False
            for _ in range(self.max_steps):
                check()
                with torch.inference_mode():
                    probabilities=torch.softmax(self.policy.actor(torch.as_tensor(obs[None],dtype=torch.float32)),dim=-1)[0]
                    action=int(torch.multinomial(probabilities,1,generator=self.generator).item())
                done=step(action,probabilities,'pickup');state=info['diagnostics'].get('notebook_gate',{})
                acquired=bool(state.get('valid') and state.get('notebook_owned') and state.get('joseph_event') and info['diagnostics'].get('room')==1)
                if acquired or done:break
            if acquired:
                self.emit(dict(kind='frozen_prefix_acquired',attempt=attempt,state=state,ui=info['diagnostics'].get('ui')))
                for confirmation in range(8):
                    if info['diagnostics'].get('ui',{}).get('active') is True:break
                    if step(2) or step(4):raise RuntimeError('Prefix ended during pickup viewer activation')
                    self.emit(dict(kind='frozen_prefix_activation',attempt=attempt,confirmation=confirmation,
                        state=info['diagnostics'].get('notebook_gate'),ui=info['diagnostics'].get('ui')))
                for reader_step in range(24):
                    task=info.get('notebook_task',{});state=info['diagnostics'].get('notebook_gate',{});ui=info['diagnostics'].get('ui',{})
                    if 'notebook_read_exit' in task.get('milestones',[]):break
                    if task.get('document_seen') and not state.get('document_visible'):action=6 if ui.get('active') else 0
                    elif state.get('document_visible'):action=5
                    elif ui.get('active'):action=4
                    elif info['diagnostics'].get('control_blocked'):action=0
                    else:action=5
                    if step(action):raise RuntimeError('Prefix ended before learning handoff')
                    self.emit(dict(kind='frozen_prefix_reader',attempt=attempt,reader_step=reader_step,action=action,
                        pages=info.get('document_pages_visited'),verified=info.get('document_read_exit_verified'),
                        task=info.get('notebook_task'),state=info['diagnostics'].get('notebook_gate'),ui=info['diagnostics'].get('ui')))
                if 'notebook_read_exit' in info.get('notebook_task',{}).get('milestones',[]):
                    handoff=self.env.get_wrapper_attr('begin_exit_learning')(info);self.frozen()
                    self.last_summary=dict(reset=self.prefix_resets,attempts=attempt,semantic_decisions=total_steps,game_updates=total_updates,
                        rewards_excluded=rewards,wall_seconds=time.monotonic()-started,source_policy_digest=self.initial_policy_digest,
                        source_sha256=self.interface['frozen_pickup_prefix']['source_sha256'],notebook_owned=True,read_exit=True,
                        prefix_excluded_from_ppo=True,handoff_room=1,learner_horizon_rebased=True,observations=90,
                        handoff_target_distance=info.get('task_distance'),
                        handoff_pose=obs[slice(*self.interface['navigation_pose_slice'])].tolist() if 'navigation_pose_slice' in self.interface else None)
                    self.emit(dict(kind='frozen_prefix_ready',**self.last_summary));self.ready=True
                    return obs,dict(handoff,frozen_prefix=self.last_summary,learning_scope='restaurant_exit_only')
            self.emit(dict(kind='frozen_prefix_attempt_failed',reset=self.prefix_resets,attempt=attempt,steps=attempt_steps,
                total_decisions=total_steps,room=info.get('diagnostics',{}).get('room'),
                milestones=info.get('notebook_task',{}).get('milestones',[]),notebook_state=info.get('diagnostics',{}).get('notebook_gate'),
                ui=info.get('diagnostics',{}).get('ui')))
        raise RuntimeError('Frozen pickup policy exhausted reset attempts; no failed-prefix data enters PPO')
    def step(self,action):
        if not self.ready:raise RuntimeError('Frozen prefix reset is required before exit learning')
        result=self.env.step(action)
        if result[2] or result[3]:self.ready=False
        return (*result[:4],dict(result[4],frozen_prefix=self.last_summary,learning_scope='restaurant_exit_only'))
    def close(self):
        if self.closed:return
        self.closed=True
        try:self.frozen()
        finally:
            try:self.log.close()
            finally:self.env.close()
