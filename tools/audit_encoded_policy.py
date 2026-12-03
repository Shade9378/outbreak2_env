"""Regression-check a redesigned policy against previously captured game states."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from src.environment.cleanrl_adapter import CleanRLActionEnv,CleanRLObservationEnv
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard


class SpaceOnly(gym.Env):
    def __init__(self,count):self.action_space=spaces.Discrete(count);self.observation_space=spaces.Box(0,1,(1,),np.float32)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    guard=StorageGuard(a.output);guard.check(force=True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True);interface=saved['interface']
    if interface.get('encoder')!='map_state_v1':raise ValueError('Redesigned state encoder required')
    description=interface['state_schema'];raw=SpaceOnly(interface['action_count'])
    env=CleanRLObservationEnv(CleanRLActionEnv(raw),description,history=interface['history'],encoder='map_state_v1')
    legacy=np.load('derived/verification/ppo_learning_audit_20261125/live/observations.npz')['observations']
    stride=sum(int(np.prod(v)) for v in description['shapes'].values());rows=[]
    for original in legacy:
        for frame in range(interface['history']):
            cursor=frame*stride;state={}
            for name,shape in sorted(description['shapes'].items()):
                size=int(np.prod(shape));state[name]=original[cursor:cursor+size].reshape(shape);cursor+=size
            encoded=env.observation(state,fresh=frame==0)
        rows.append(encoded)
    boundary=SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space)
    agent=make_agent(upstream_module().Agent,boundary,interface);agent.load_state_dict(saved['agent']);agent.eval()
    with torch.inference_mode():
        x=torch.tensor(np.stack(rows));prob=agent.actor(x).softmax(-1);value=agent.get_value(x)
        latent=agent.actor[0](x);hidden=agent.actor[1][1](agent.actor[1][0](latent))
    report=dict(observations=len(rows),max_action_probability_sd=float(prob.std(0).max()),
        critic_value_sd=float(value.std()),actor_saturation=float((hidden.abs()>.99).float().mean()),
        finite=bool(torch.isfinite(prob).all() and torch.isfinite(value).all()),
        distinct_argmax_actions=sorted(set(prob.argmax(-1).tolist())),
        limitation='Historical states from the same starting room; sensitivity is not task success')
    guard.check(force=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));env.close()


if __name__=='__main__':main()
