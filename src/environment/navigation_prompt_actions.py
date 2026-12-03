"""Navigation plus bounded, verified document-page and prompt controls."""
import hashlib
import json
import time
import math
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np


class NavigationPromptActionEnv(gym.Wrapper):
    def __init__(self,env,wall_time_scale=1):
        super().__init__(env);self.indices=(0,5,3,4,9,None,10)
        if not math.isfinite(wall_time_scale) or not 1<=wall_time_scale<=20:raise ValueError('Wall-time scale must be 1..20')
        self.wall_limit=20*wall_time_scale
        original=env.get_wrapper_attr('catalog')
        self.tab_next=len(original['actions'])
        env.catalog=dict(original,actions=list(original['actions'])+[dict(name='file_tab_next',phases=[
            dict(action=[0,0,0,0,0,0,1,0,0],updates=3,extra=[]),
            dict(action=[0]*9,updates=2,extra=[])])])
        self.gate_yes=len(env.catalog['actions']);self.gate_no=self.gate_yes+1;self.gate_confirm=self.gate_yes+2
        for name,buttons in (('gate_select_yes',[3,0,0,0,0,0,0,0,0]),
                ('gate_select_no',[4,0,0,0,0,0,0,0,0]),('gate_confirm',[0,1,0,0,0,0,0,0,0])):
            env.catalog['actions'].append(dict(name=name,phases=[dict(action=buttons,updates=6,extra=[]),
                dict(action=[0]*9,updates=2,extra=[])]))
        self.gate_exit=len(env.catalog['actions'])
        env.catalog['actions'].append(dict(name='gate_exit_completed_question',phases=[
            dict(action=[0]*9,updates=6,extra=['START']),dict(action=[0]*9,updates=2,extra=[])]))
        env.action_space=spaces.Discrete(len(env.catalog['actions']))
        self.action_space=spaces.Discrete(7)
        rows=[original['actions'][i] for i in self.indices[:5]]
        rows.extend([dict(name='read_notebook_and_exit',phases=[]),original['actions'][10]])
        self.catalog=dict(original,version='outbreak.navigation_prompt.v1',actions=rows,
            document='Observed Joseph file pages, then bounded Circle exit; no navigation automation',
            contextual_confirm='Interact reads/exits an already-open Joseph viewer; world pickup itself remains a separate action',
            gate='Guarded Yes/No with six-unit taps; completed gate actor cleanup uses bounded Start tap and UI exit readback',
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        self.catalog['sha256']=hashlib.sha256(json.dumps(self.catalog,sort_keys=True).encode()).hexdigest()

    def gate_question(self,accept):
        result=None;total=0.;elapsed=0.;phases=[];started=time.monotonic()
        def call(index):
            nonlocal result,total,elapsed
            if time.monotonic()-started>self.wall_limit:raise TimeoutError('Gate question wall limit')
            result=self.env.step(np.int64(index));total+=result[1];elapsed+=result[4].get('total_elapsed_updates',0)
            phases.extend(result[4].get('semantic_phases',[]))
            return result[4].get('diagnostics',{}).get('notebook_gate',{})
        state=call(0)
        for _ in range(16):
            if not state.get('gate_prompt_visible') or state.get('gate_prompt_ready'):break
            state=call(0)
        if state.get('gate_prompt_visible'):
            if not state.get('gate_prompt_ready'):raise RuntimeError('Gate question did not become ready')
            desired=0 if accept else 1
            if state.get('gate_choice')!=desired:state=call(self.gate_yes if accept else self.gate_no)
            if not state.get('gate_prompt_visible') or state.get('gate_choice')!=desired:
                raise RuntimeError('Gate choice readback mismatch')
            state=call(self.gate_confirm)
            for _ in range(60):
                if not state.get('gate_prompt_visible') and (state.get('raw',{}).get('gate_allocated')==0 or
                        state.get('raw',{}).get('gate_phase') in (5,6)):break
                state=call(0)
            else:raise RuntimeError('Gate question did not exit within bounded wait: '+json.dumps(state,sort_keys=True))
            if state.get('raw',{}).get('gate_allocated')==1 and state.get('raw',{}).get('gate_phase') in (5,6):
                for _ in range(30):state=call(0)
                raw=self.env.unwrapped
                if hasattr(raw,'backend') and hasattr(raw,'updates_per_action'):
                    previous=raw.updates_per_action
                    raw.backend.set_extra_buttons(['START']);raw.updates_per_action=6
                    try:
                        result=raw.step(np.zeros(9,np.int64));total+=result[1]
                        elapsed+=result[4].get('total_elapsed_updates',0)
                        phases.append(dict(action=[0]*9,extra=['START'],updates=6,reason='gate_cleanup_direct',
                            elapsed_updates=result[4].get('total_elapsed_updates'),
                            **{key:result[4].get(key) for key in ('input_applied','input_start_tick','input_hold_updates',
                                'pre_input_elapsed_updates','fast_input_timing','input_release_tick','completion_wait_updates','input_clock')}))
                        state=result[4].get('diagnostics',{}).get('notebook_gate',{})
                    finally:raw.backend.release();raw.updates_per_action=previous
                else:state=call(self.gate_exit)
                for _ in range(4):
                    ui=result[4].get('diagnostics',{}).get('ui',{})
                    if ui.get('valid') is True and ui.get('active') is False:break
                    state=call(10)
                else:raise RuntimeError('Gate cleanup left an active or unknown UI')
                for _ in range(8):
                    if state.get('raw',{}).get('gate_allocated')==0:break
                    state=call(0)
                else:raise RuntimeError('Completed gate actor cleanup failed: '+json.dumps(result[4].get('diagnostics',{}),sort_keys=True))
        obs,_,term,trunc,info=result
        return obs,total,term,trunc,dict(info,total_elapsed_updates=elapsed,semantic_phases=phases,
            gate_question_handled=True,gate_question_answer='yes' if accept else 'no')

    def step(self,action):
        if not self.action_space.contains(action):raise ValueError('Invalid prompt navigation action')
        state=(getattr(self.env.unwrapped,'_last',None).diagnostics or {}).get('notebook_gate',{})
        if int(action)==4 and state.get('document_visible') and state.get('document_id')==2:
            result=self.step(np.int64(5))
            return (*result[:4],dict(result[4],contextual_document_confirm=True))
        if int(action) in (4,6) and state.get('gate_prompt_visible'):
            return self.gate_question(accept=int(action)==4)
        if int(action)!=5:
            result=self.env.step(np.int64(self.indices[int(action)]))
            if int(action)==4 and not (result[2] or result[3]) and result[4].get('diagnostics',{}).get('notebook_gate',{}).get('gate_prompt_visible'):
                handled=self.gate_question(accept=True);info=dict(handled[4])
                info['total_elapsed_updates']=result[4].get('total_elapsed_updates',0)+info.get('total_elapsed_updates',0)
                info['semantic_phases']=result[4].get('semantic_phases',[])+info.get('semantic_phases',[])
                return handled[0],result[1]+handled[1],handled[2],handled[3],info
            return result
        result=None;total=0.;elapsed=0.;phases=[];pages=set();closed=False;started=time.monotonic()
        def call(index):
            nonlocal result,total,elapsed
            if time.monotonic()-started>self.wall_limit:raise TimeoutError('Document macro wall limit')
            result=self.env.step(np.int64(index));total+=result[1];elapsed+=result[4].get('total_elapsed_updates',0)
            phases.extend(result[4].get('semantic_phases',[]))
            state=result[4].get('diagnostics',{}).get('notebook_gate',{})
            if state.get('document_visible') and state.get('document_id')==2:pages.add(state.get('page'))
            return state
        state=(getattr(self.env.unwrapped,'_last',None).diagnostics or {}).get('notebook_gate',{})
        if state.get('notebook_owned') and not state.get('document_visible'):
            state=call(0)
            if result[4]['diagnostics']['ui'].get('active') is False:state=call(24)
            for _ in range(4):
                if state.get('document_visible'):break
                raw=state.get('raw',{})
                ui=result[4].get('diagnostics',{}).get('ui',{})
                if raw.get('kind')==0 and ui.get('valid') is True and ui.get('active') is False:state=call(24)
                elif raw.get('kind')==1:state=call(self.tab_next if raw.get('tab') not in (2,3) else 9)
                for _ in range(3):state=call(0)
        if state.get('document_visible') and state.get('document_id')==2:
            if state.get('page_count')!=3:raise RuntimeError('Unexpected notebook page count')
            pages.add(state.get('page'))
            for _ in range(3):
                if state.get('page')==0:break
                call(0);state=call(3)
            for _ in range(6):
                if 2 in pages:break
                call(0);state=call(4)
                if result[2] or result[3]:break
            if not (result and (result[2] or result[3])) and 2 in pages:
                for _ in range(4):
                    state=call(10)
                    if result[2] or result[3]:break
                    if result[4]['diagnostics']['ui'].get('active') is False:
                        closed=True;break
        if result is None:call(0)
        obs,_,term,trunc,info=result
        if state.get('document_visible') and not closed:raise RuntimeError('Notebook UI failed bounded read/exit')
        return obs,total,term,trunc,dict(info,total_elapsed_updates=elapsed,semantic_phases=phases,
            semantic_name='read_notebook_and_exit',document_pages_visited=sorted(v for v in pages if isinstance(v,int)),
            document_read_exit_verified=closed and {0,1,2}<=pages)

    def synchronize(self):return self.env.synchronize()
