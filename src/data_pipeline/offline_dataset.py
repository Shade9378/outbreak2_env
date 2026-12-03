"""Quality-filtered exported transitions for library-backed offline learners."""
from collections import deque
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import numpy as np
from src.environment.actions import validate
from src.environment.cleanrl_adapter import CleanRLActionEnv


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(manifest):
    hashes = manifest['source_hashes']
    return (hashes['inputs.jsonl'], hashes['states.jsonl'])


@dataclass
class OfflineData:
    observations: np.ndarray
    next_observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray
    interface: dict
    sources: list


def load_exports(paths, *, algorithm='bc', mode='state', history=4, allow_diagnostic=False):
    if algorithm not in ('bc', 'cql', 'iql') or mode not in ('state','visual','hybrid'):
        raise ValueError('Unsupported offline algorithm or observation mode')
    if type(history) is not int or history < 1:
        raise ValueError('Positive history required')
    output = {k:[] for k in ('observations','next_observations','actions','rewards','terminals')}
    sources = []; seen = set(); interface = None
    for folder in map(Path, paths):
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('dataset_schema') not in ('outbreak.demonstrations.v1','outbreak.demonstrations.v2'):
            raise ValueError('Unsupported exported dataset schema')
        if sha256(folder/'transitions.npz') != manifest['transitions_sha256']:
            raise ValueError('Transitions hash mismatch')
        key = identity(manifest)
        if key in seen:
            raise ValueError('Repeated recording/reward view; use each recording once')
        seen.add(key)
        settings = manifest.get('session',{}).get('settings',{})
        diagnostic = any(v is True for k,v in settings.items() if k.startswith('diagnostic_'))
        if diagnostic and not allow_diagnostic:
            raise ValueError('Diagnostic fixture requires --allow-diagnostic; it is not an expert demonstration')
        binding = manifest['binding']; action_mode = manifest['action_mode']
        if binding.get('verified') is not True or action_mode not in ('tank','modern') or binding['mode'] != action_mode:
            raise ValueError('Verified raw tank/modern bindings required')
        if algorithm == 'iql' and action_mode != 'modern':
            raise ValueError('d3rlpy IQL is continuous; tank actions use discrete CQL')
        if algorithm == 'cql' and action_mode != 'tank':
            raise ValueError('This CQL path uses discrete tank actions; modern actions use IQL')
        with np.load(folder/'transitions.npz', allow_pickle=False) as archive:
            a = {k:archive[k] for k in archive.files}
        n = len(a['obs'])
        if not n or any(len(v) != n for v in a.values()):
            raise ValueError('Empty or inconsistent transition arrays')
        if a['obs'].shape != a['next_obs'].shape or a['obs'].ndim != 2:
            raise ValueError('Expected flattened current/next state arrays')
        description = manifest['observation']
        if sum(int(np.prod(s)) for s in description['shapes'].values()) != a['obs'].shape[1]:
            raise ValueError('Observation description differs from stored features')
        if not np.isfinite(a['obs']).all() or not np.isfinite(a['next_obs']).all():
            raise ValueError('Nonfinite state observations')
        menus = binding.get('raw_menu_buttons',False); no_pause = binding.get('exclude_raw_pause',False)
        actions = np.array([validate(row,action_mode,menus,no_pause) for row in a['actions']])
        if action_mode == 'tank':
            button_count = actions.shape[1]-1
            encoding = {8:'raw_tank_discrete',9:'raw_tank_with_inventory',10:'raw_tank_with_menus'}[button_count]
            action_size = 9*(1<<button_count)
            actions = np.array([CleanRLActionEnv.encode_tank(row) for row in actions],np.int64).reshape(-1,1)
        else:
            action_size = actions.shape[1]
            encoding = {10:'raw_modern_box',11:'raw_modern_with_inventory',12:'raw_modern_with_menus'}[action_size]
            actions[:,2:] = 2*actions[:,2:]-1
        reward = manifest.get('reward',dict(mode='outcome'))
        current = dict(observation_mode=mode,history=history,
            features=a['obs'].shape[1] if mode=='state' else 3072 if mode=='visual' else a['obs'].shape[1]+3072,
            state_schema=None if mode=='visual' else description,
            pixels=None if mode=='state' else dict(width=64,height=48,channels=1,encoding='grayscale_uint8'),
            action_encoding=encoding,action_count=action_size if action_mode=='tank' else None,
            action_shape=[action_size] if action_mode=='modern' else [],
            action_set='raw',action_mode=action_mode,reward=reward,
            raw_menu_buttons=menus,exclude_raw_pause=no_pause)
        if interface is not None and current != interface:
            raise ValueError('Dataset observation/action/reward interfaces differ')
        interface = current
        keep = np.asarray(a['bc_mask' if algorithm=='bc' else 'rl_mask'],bool).copy()
        obs = a['obs'].astype(np.float32); nxt = a['next_obs'].astype(np.float32)
        if mode != 'state':
            vision = manifest.get('vision',{})
            for name in ('pixels','next_pixels'):
                if sha256(folder/(name+'.npy')) != vision.get(name+'_sha256'):
                    raise ValueError('Pixels hash mismatch or missing frame extraction')
            pixels = np.load(folder/'pixels.npy',allow_pickle=False)
            next_pixels = np.load(folder/'next_pixels.npy',allow_pickle=False)
            if pixels.shape != (n,1,48,64) or next_pixels.shape != pixels.shape or pixels.dtype != np.uint8 or next_pixels.dtype != np.uint8:
                raise ValueError('Expected aligned uint8 Nx1x48x64 pixels')
            keep &= a['visual_mask'] & a['next_visual_mask']
            p = pixels.reshape(n,-1).astype(np.float32)/255
            q = next_pixels.reshape(n,-1).astype(np.float32)/255
            obs,nxt = (p,q) if mode=='visual' else (np.concatenate([obs,p],1),np.concatenate([nxt,q],1))
        if not np.isfinite(a['rewards']).all() or not np.isfinite(a['duration_s']).all() or (a['duration_s']<=0).any():
            raise ValueError('Invalid rewards or durations')
        window = deque(maxlen=history); kept = []
        for i in range(n):
            continuous = (i>0 and keep[i-1] and not a['sequence_start'][i] and
                          a['start_ns'][i] == a['end_ns'][i-1] and
                          not a['terminated'][i-1] and not a['truncated'][i-1] and
                          np.array_equal(obs[i],nxt[i-1]))
            if not keep[i]:
                window.clear(); continue
            if not continuous or not window:
                window.clear();window.extend([obs[i]]*history)
            else:
                window.append(obs[i])
            following = list(window)[1:]+[nxt[i]] if history>1 else [nxt[i]]
            output['observations'].append(np.concatenate(window))
            output['next_observations'].append(np.concatenate(following))
            output['actions'].append(actions[i]);output['rewards'].append(a['rewards'][i])
            output['terminals'].append(a['terminated'][i]);kept.append(i)
        sources.append(dict(path=str(folder.resolve()),manifest_sha256=sha256(folder/'manifest.json'),
                            identity=list(key),diagnostic=diagnostic,available=n,selected=len(kept),
                            duration_s_range=[float(a['duration_s'].min()),float(a['duration_s'].max())]))
    if not output['observations']:
        raise ValueError('No quality-eligible transitions')
    return OfflineData(**{k:np.asarray(v,dtype=np.int64 if k=='actions' and interface['action_mode']=='tank' else np.float32)
                           for k,v in output.items()},interface=interface,sources=sources)


def replay_buffer(data):
    from d3rlpy.constants import ActionSpace
    from d3rlpy.dataset import ReplayBuffer, InfiniteBuffer, Episode, BasicTransitionPicker
    @dataclass(frozen=True)
    class ExplicitEpisode(Episode):
        exported_terminal: float = 0.
    class ExplicitPicker(BasicTransitionPicker):
        def __call__(self,episode,index):
            return replace(super().__call__(episode,index),terminal=episode.exported_terminal)
    episodes = [ExplicitEpisode(np.stack([o,n]),np.stack([a,a]),np.array([[r],[0]],np.float32),False,float(t))
                for o,n,a,r,t in zip(data.observations,data.next_observations,data.actions,data.rewards,data.terminals)]
    discrete = data.interface['action_mode']=='tank'
    return ReplayBuffer(InfiniteBuffer(),episodes=episodes,transition_picker=ExplicitPicker(),
                        action_space=ActionSpace.DISCRETE if discrete else ActionSpace.CONTINUOUS,
                        action_size=data.interface['action_count'] if discrete else data.actions.shape[1])
