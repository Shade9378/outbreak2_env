"""Ordered notebook/gate milestones with episode-local one-time reward latches."""
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


MILESTONES=('restaurant_door','restaurant_entry','notebook_acquired','notebook_read_exit','returned_outside','gate_interaction')


class NotebookGateObjective(gym.Wrapper):
    def __init__(self,env,config):
        super().__init__(env);self.config=dict(config);self.task=config['task']
        self.gamma=float(config.get('gamma',.995));self.scale=float(config.get('reward_scale',100))
        self.success_mode=self.task.get('success_mode','gate_interaction')
        if self.success_mode not in ('gate_interaction','notebook_pickup','restaurant_exit','zoo_entry'):raise ValueError('Unknown notebook curriculum goal')
        if self.success_mode=='zoo_entry' and self.task.get('zoo_room')!=4:raise ValueError('Only the recorded 0400300 to 0400400 gate edge is supported')
        self.success_milestone={'gate_interaction':'gate_interaction','notebook_pickup':'notebook_acquired','restaurant_exit':'returned_outside','zoo_entry':'zoo_entry'}[self.success_mode]
        self.bonuses=self.task['bonuses'];self.horizon=int(self.task['horizon'])
        required=set(MILESTONES)|({'zoo_entry'} if self.success_mode=='zoo_entry' else set())
        active=required-({'gate_interaction'} if self.success_mode=='restaurant_exit' else set())
        if set(self.bonuses)!=required or any(not math.isfinite(v) or v<0 for v in self.bonuses.values()) or any(self.bonuses[name]<=0 for name in active):
            raise ValueError('Active milestones require positive finite rewards')
        if self.success_mode=='restaurant_exit' and self.bonuses['gate_interaction']!=0:raise ValueError('Restaurant exit stage cannot reward the gate')
        if not 0<self.gamma<1 or self.scale<=0 or self.horizon<1:raise ValueError('Invalid notebook task budget/reward')
        self.seen=set();self.read_seen=False;self.pages=set();self.steps=0;self.previous=0.;self.best_distance=None
        self.ui_fingerprint=None;self.ui_stale_steps=0
        self.last_free_room=None

    def target(self,room):
        if 'restaurant_entry' not in self.seen:return self.task['entrance'],3
        notebook_done='notebook_read_exit' in self.seen or (self.success_mode=='zoo_entry' and not self.task.get('require_read_exit') and 'notebook_acquired' in self.seen)
        if not notebook_done:return self.task['notebook'],1
        if self.success_mode=='restaurant_exit':return self.task['exit'],1
        if 'returned_outside' not in self.seen:return self.task['exit'],1
        if self.success_mode=='zoo_entry' and 'gate_interaction' in self.seen:return self.task['gate_entry'],3
        return self.task['gate'],3

    def progress(self,obs,info,action):
        d=info['diagnostics'];state=d.get('notebook_gate',{})
        if state.get('valid') is not True:raise RuntimeError('Notebook/gate evidence unavailable')
        room=d['room'];ui=d.get('ui',{});free=d.get('control_blocked') is False
        gained=[]
        def once(name,condition):
            if condition and name not in self.seen:self.seen.add(name);gained.append(name)
        entered=room==1 and free
        door_open=room==3 and bool(obs['door_valid'][0,5]) and int(round(float(obs['doors'][0,5])*2))==2
        once('restaurant_door',door_open or entered)
        once('restaurant_entry',entered and 'restaurant_door' in self.seen)
        acquired=bool(state.get('notebook_owned')) and bool(state.get('joseph_event'))
        once('notebook_acquired',acquired and room==1 and 'restaurant_entry' in self.seen)
        if 'notebook_acquired' in self.seen:
            if state.get('document_visible') and state.get('document_id')==2 and state.get('page_count')==3:
                self.pages.add(state.get('page'))
            self.pages.update(info.get('document_pages_visited',[]))
            self.read_seen={0,1,2}<=self.pages
        once('notebook_read_exit','notebook_acquired' in self.seen and self.read_seen and
            state.get('document_visible') is False and ui.get('valid') is True and ui.get('active') is False and free)
        outside_ready='notebook_read_exit' in self.seen or (self.success_mode=='zoo_entry' and not self.task.get('require_read_exit') and 'notebook_acquired' in self.seen and
            state.get('document_visible') is False and ui.get('valid') is True and ui.get('active') is False)
        once('returned_outside',outside_ready and acquired and 'notebook_acquired' in self.seen and
            self.last_free_room==1 and room==3 and free and ui.get('valid') is True and ui.get('active') is False)
        zoo_crossing=self.success_mode=='zoo_entry' and room==self.task.get('zoo_room',4) and self.last_free_room==3
        once('gate_interaction',self.success_mode!='restaurant_exit' and 'returned_outside' in self.seen and (room==3 or zoo_crossing) and free and
            ui.get('valid') is True and ui.get('active') is False and (state.get('gate_solved') is True or zoo_crossing))
        if self.success_mode=='zoo_entry':
            once('zoo_entry',zoo_crossing and 'gate_interaction' in self.seen and free)
        if free:self.last_free_room=room
        return gained

    def enrich(self,obs,info,gained=()):
        if not (obs['room_valid'][0] and obs['player_valid'][0] and obs['player_valid'][2]):
            raise RuntimeError('Notebook task needs valid room/position')
        allowed=(1,3,self.task.get('zoo_room',4)) if self.success_mode=='zoo_entry' else (1,3)
        if info['diagnostics'].get('room') not in allowed:raise RuntimeError('Notebook task left validated scope')
        room=info['diagnostics']['room'];target,target_room=self.target(room)
        point=np.asarray(obs['player'])[[0,2]].astype(float)*10000
        delta=(np.asarray(target)-point)/1000;distance=float(np.linalg.norm(delta)*1000)
        self.best_distance=distance if self.best_distance is None else min(self.best_distance,distance)
        d=info['diagnostics'];state=d.get('notebook_gate',{});ui=d.get('ui',{})
        features=[float(name in self.seen) for name in MILESTONES]+[float(self.read_seen),
            float(room==1),float(room==3),*np.clip(delta,-20,20),float(room==target_room),
            float(ui.get('valid') is True),float(ui.get('active') is True),
            float(state.get('document_visible') is True),float(state.get('gate_prompt_visible') is True)]
        potential=.5/(1+distance/4000) if room==target_room else 0.
        task=dict(milestones=sorted(self.seen),new_milestones=list(gained),features=features,
            document_seen=self.read_seen,target=list(target),target_room=target_room)
        return dict(info,notebook_task=task,task_distance=distance,task_best_distance=self.best_distance,
            task_success=self.success_milestone in self.seen,learning_objective=self.config),potential,distance

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs);self.seen=set();self.read_seen=False;self.pages=set();self.steps=0;self.best_distance=None
        self.ui_fingerprint=None;self.ui_stale_steps=0
        self.last_free_room=info['diagnostics']['room'] if info['diagnostics'].get('control_blocked') is False else None
        if info['diagnostics'].get('notebook_gate',{}).get('notebook_owned'):
            raise RuntimeError('Notebook already owned after protected reset')
        info,self.previous,_=self.enrich(obs,info)
        return obs,info

    def begin_exit_learning(self,info):
        d=info.get('diagnostics',{});state=d.get('notebook_gate',{});ui=d.get('ui',{})
        required={'restaurant_entry','notebook_acquired','notebook_read_exit'}
        if self.success_mode!='restaurant_exit' or not required.issubset(self.seen):raise RuntimeError('Exit learning requires genuine same-episode pickup/read')
        if d.get('room')!=1 or d.get('control_blocked') is not False or ui.get('valid') is not True or ui.get('active') is not False:
            raise RuntimeError('Exit learning handoff is not controllable inside restaurant')
        if state.get('valid') is not True or not state.get('notebook_owned') or not state.get('joseph_event') or state.get('document_visible'):
            raise RuntimeError('Exit learning handoff lost notebook or left document UI open')
        if self.last_free_room!=1 or 'returned_outside' in self.seen:raise RuntimeError('Exit learning handoff already crossed the door')
        self.steps=0;self.ui_stale_steps=0;self.ui_fingerprint=None
        return dict(info,exit_learning_handoff=dict(steps_rebased=0,potential_preserved=self.previous,
            milestones_preserved=sorted(self.seen),real_pickup_required=True))

    def process(self,result,action,count):
        obs,base,term,trunc,info=result;self.steps+=int(count)
        state=info['diagnostics'].get('notebook_gate',{});ui=info['diagnostics'].get('ui',{})
        fingerprint=(state.get('raw',{}).get('tab'),state.get('raw',{}).get('mode'),state.get('document_id'),state.get('page'),
            state.get('gate_prompt_visible'),state.get('gate_choice'),state.get('raw',{}).get('gate_phase'),state.get('raw',{}).get('gate_delay'))
        self.ui_stale_steps=self.ui_stale_steps+int(count) if (ui.get('active') or state.get('gate_prompt_visible')) and fingerprint==self.ui_fingerprint else 0
        self.ui_fingerprint=fingerprint
        if self.ui_stale_steps>=120:raise RuntimeError('UI softlock guard: 120 decisions without prompt progress')
        duration=float(info.get('total_elapsed_updates',0))/30
        if not math.isfinite(duration) or duration<0:raise RuntimeError('Invalid notebook action duration')
        gained=self.progress(obs,info,action);bonus=sum(self.bonuses[name] for name in gained)
        info,potential,distance=self.enrich(obs,info,gained)
        terminal=bool(info['task_success'] and not info.get('failure'))
        if info.get('failure'):bonus=-1.;terminal=False
        term=bool(term or terminal)
        if not term and self.steps>=self.horizon:trunc=True;info=dict(info,truncation_reason='notebook_gate_horizon')
        discount=self.gamma**duration
        shaping=discount*(0. if term else potential)-self.previous
        cost=-.001*duration*distance/(distance+4000)
        reward=self.scale*(discount*bonus+shaping+cost);self.previous=potential
        return obs,reward,term,trunc,dict(info,task_success=terminal,transition_discount=discount,
            elapsed_reference_units=duration,reward_terms=dict(base=bonus,discounted_base=discount*bonus,
                potential_shaping=shaping,navigation_cost=cost,reward_scale=self.scale,
                unscaled_reward=reward/self.scale))

    def step(self,action):return self.process(self.env.step(action),int(action),True)
    def synchronize(self):return self.process(self.env.synchronize(),None,False)


class NotebookTaskContext(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env);self.width=16
        self.observation_space=spaces.Box(-np.inf,np.inf,(env.observation_space.shape[0]+self.width,),np.float32)
        self.interface=dict(env.interface,notebook_context=dict(version='notebook_gate_context_v1',features=self.width))

    def convert(self,result):
        obs,*rest=result;info=rest[-1];context=np.asarray(info['notebook_task']['features'],np.float32)
        if context.shape!=(self.width,) or not np.isfinite(context).all():raise RuntimeError('Invalid notebook context')
        return (np.concatenate((obs,context)),*rest)
    def reset(self,**kwargs):return self.convert(self.env.reset(**kwargs))
    def step(self,action):return self.convert(self.env.step(action))
    def synchronize(self):return self.convert(self.env.synchronize())
