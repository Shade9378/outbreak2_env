"""Gymnasium space adapters for upstream CleanRL policies."""
from collections import deque
import hashlib
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from src.environment.observations import flatten


class CleanRLActionEnv(gym.ActionWrapper):
    def __init__(self,env):
        super().__init__(env)
        space=env.action_space
        if isinstance(space,spaces.Discrete):
            self.encoding='semantic_discrete'
        elif isinstance(space,spaces.MultiDiscrete) and list(space.nvec) in ([9]+[2]*8,[9]+[2]*9,[9]+[2]*10):
            self.button_count=len(space.nvec)-1
            self.encoding={8:'raw_tank_discrete',9:'raw_tank_with_inventory',10:'raw_tank_with_menus'}[self.button_count]
            self.action_space=spaces.Discrete(9*(1<<self.button_count))
        elif isinstance(space,spaces.Box) and space.shape in ((10,),(11,),(12,)):
            self.encoding={10:'raw_modern_box',11:'raw_modern_with_inventory',12:'raw_modern_with_menus'}[space.shape[0]]
            self.action_space=spaces.Box(-1,1,space.shape,np.float32)
        else:
            raise ValueError('Unsupported CleanRL action space')

    @staticmethod
    def encode_tank(action):
        from src.environment.actions import validate
        a=validate(action,'tank',np.shape(action) in ((10,),(11,)),np.shape(action)==(10,)).astype(np.int64)
        return int(a[0]*(1<<(len(a)-1))+sum(int(v)<<i for i,v in enumerate(a[1:])))

    def action(self,action):
        if self.encoding in ('raw_tank_discrete','raw_tank_with_inventory','raw_tank_with_menus'):
            if not self.action_space.contains(action):raise ValueError('Invalid encoded raw action')
            return np.array([int(action)//(1<<self.button_count)]+[(int(action)>>i)&1 for i in range(self.button_count)],np.int64)
        if self.encoding in ('raw_modern_box','raw_modern_with_inventory','raw_modern_with_menus'):
            a=np.asarray(action,np.float32)
            if a.shape!=self.action_space.shape or not np.isfinite(a).all():raise ValueError('Invalid modern action')
            return np.concatenate([np.clip(a[:2],-1,1),(a[2:]>0).astype(np.float32)])
        if not self.action_space.contains(action):raise ValueError('Invalid semantic action')
        return np.int64(action)

    def synchronize(self):return self.env.synchronize()


class CleanRLObservationEnv(gym.Wrapper):
    def __init__(self,env,description,mode='state',history=4,capture=None,encoder='legacy'):
        super().__init__(env)
        if mode not in ('state','visual','hybrid') or not isinstance(history,int) or history<1:
            raise ValueError('Invalid observation mode/history')
        if mode!='state' and capture is None:raise ValueError('Visual modes require a capture provider')
        if encoder not in ('legacy','map_state_v1'):raise ValueError('Unknown policy encoder')
        self.encoder=encoder
        self.mode=mode;self.description=description;self.history=deque(maxlen=history);self.capture=capture
        self.dynamic_shapes={k:v for k,v in description.get('shapes',{}).items() if k not in ('map','map_bounds','map_valid')}
        if encoder!='legacy' and mode!='visual':
            self.dynamic_shapes['player_categories']=(672,)
            self.dynamic_shapes['enemy_types']=(50,33)
        size=0 if mode=='visual' else sum(int(np.prod(v)) for v in description['shapes'].values())
        size+=3072 if mode!='state' else 0
        self.observation_space=spaces.Box(-np.inf,np.inf,(size*history,),np.float32)
        action=env.action_space
        try:action_catalog=env.get_wrapper_attr('catalog')
        except AttributeError:action_catalog=None
        self.interface=dict(observation_mode=mode,history=history,features=size,
            state_schema=None if mode=='visual' else description,
            pixels=None if mode=='state' else dict(width=64,height=48,channels=1,encoding='grayscale_uint8'),
            action_encoding=env.encoding,action_count=int(action.n) if isinstance(action,spaces.Discrete) else None,
            action_catalog=action_catalog)
        self._closed=False
        if encoder!='legacy':
            dynamic_size=sum(int(np.prod(v)) for v in self.dynamic_shapes.values()) if mode!='visual' else 0
            pixels=3072 if mode!='state' else 0
            static_shapes={k:v for k,v in description.get('shapes',{}).items() if k in ('map','map_bounds','map_valid')} if mode!='visual' else {}
            static_size=sum(int(np.prod(v)) for v in static_shapes.values())
            encoder_hash=hashlib.sha256((Path(__file__).resolve().parents[2]/'tools/cleanrl_models.py').read_bytes()).hexdigest()
            self.interface.update(encoder=encoder,encoder_sha256=encoder_hash,features=dynamic_size+pixels,
                layout=dict(dynamic_shapes=self.dynamic_shapes if mode!='visual' else {},static_shapes=static_shapes,
                    dynamic_size=dynamic_size,pixel_size=pixels,static_size=static_size,history=history))
            self.observation_space=spaces.Box(-np.inf,np.inf,((dynamic_size+pixels)*history+static_size,),np.float32)

    def observation(self,obs,fresh=False):
        if fresh:self.history.clear()
        pieces=[]
        if self.mode!='visual':
            shapes=self.description['shapes']
            if set(obs)!=set(shapes) or any(np.shape(obs[k])!=tuple(shapes[k]) for k in shapes):
                raise ValueError('Telemetry schema mismatch')
            if self.encoder=='legacy':pieces.append(flatten(obs))
            else:
                dynamic={k:obs[k] for k in self.dynamic_shapes if k in obs}
                codes=[]
                for field,bins in (('character',16),('action_category',16),('action_id',256),('action_phase',128),('equipped',256)):
                    index=self.description['player_fields'].index(field)
                    raw=int(round(float(obs['player'][index])*65536))
                    code=np.zeros(bins,np.float32)
                    if obs['player_valid'][index]:code[raw if 0<=raw<bins-1 else bins-1]=1
                    codes.append(code)
                dynamic['player_categories']=np.concatenate(codes)
                kinds=np.rint(obs['enemies'][:,self.description['enemy_fields'].index('type')]*255).astype(int)
                typed=np.zeros((50,33),np.float32)
                for i,kind in enumerate(kinds):
                    if obs['enemy_mask'][i]:typed[i,kind if 0<=kind<32 else 32]=1
                dynamic['enemy_types']=typed
                pieces.append(flatten(dynamic))
        if self.mode!='state':
            pixels=np.asarray(self.capture())
            if pixels.shape!=(1,48,64) or pixels.dtype!=np.uint8:raise ValueError('Expected uint8 1x48x64 capture')
            pieces.append(pixels.ravel().astype(np.float32)/255)
        row=np.concatenate(pieces).astype(np.float32)
        if not np.isfinite(row).all():raise ValueError('Nonfinite policy observation')
        if not self.history:
            for _ in range(self.history.maxlen):self.history.append(row.copy())
        else:self.history.append(row)
        stacked=np.concatenate(self.history)
        if self.encoder!='legacy' and self.mode!='visual':
            stacked=np.concatenate([stacked,flatten({k:obs[k] for k in self.interface['layout']['static_shapes']})])
        return stacked

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        ui=info.get('diagnostics',{}).get('ui',{})
        if ui.get('valid') is True and ui.get('kind')==4 and self.env.encoding not in ('raw_tank_with_menus','raw_modern_with_menus'):
            self.env.unwrapped.backend.release()
            raise RuntimeError('Reset save is in the pause menu but this action preset excludes pause; use a gameplay-ready reset save')
        if 'control_blocked' in info.get('diagnostics',{}) and info['diagnostics']['control_blocked'] is not False:
            obs,_,term,trunc,info=self.env.synchronize()
            if term or trunc:raise RuntimeError('Reset did not regain control')
        return self.observation(obs,fresh=True),info

    def step(self,action):
        obs,reward,term,trunc,info=self.env.step(action)
        if info.get('truncation_reason') in ('counter_timeout','completion_timeout'):
            error=TimeoutError(f"{info['truncation_reason']}; CleanRL run stopped without training on invalid transition")
            error.transition_info=info
            raise error
        return self.observation(obs),reward,term,trunc,info

    def synchronize(self):
        obs,reward,term,trunc,info=self.env.synchronize()
        if trunc:raise TimeoutError('Neutral-gap synchronization timed out')
        return self.observation(obs,fresh=True),reward,term,trunc,info

    def release(self):self.env.unwrapped.backend.release()

    def close(self):
        if self._closed:return
        self._closed=True
        try:self.env.close()
        finally:
            if self.capture and hasattr(self.capture,'close'):self.capture.close()
