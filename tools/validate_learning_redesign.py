"""Bounded controlled learning gate using captured full-size room observations."""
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
from tools.cleanrl_runtime import Runtime,upstream_module
from tools.storage_guard import StorageGuard


class ContextRoom(gym.Env):
    def __init__(self,description,template):
        self.description=description;self.template=template;self.t=0
        self.action_space=spaces.Discrete(2)
        self.observation_space=spaces.Dict({k:spaces.Box(-np.inf,np.inf,tuple(v),np.float32) for k,v in description['shapes'].items()})
    def observation(self):
        state={k:v.copy() for k,v in self.template.items()};state['heading_sincos']=np.eye(2,dtype=np.float32)[self.t%2]
        return state
    def reset(self,**kwargs):self.t=0;return self.observation(),dict(game_counter=0)
    def step(self,action):
        reward=float(action==self.t%2);self.t+=1
        return self.observation(),reward,self.t==64,False,dict(game_counter=self.t,total_elapsed_updates=1)
    def synchronize(self):return self.observation(),0.,False,False,dict(game_counter=self.t)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=4096);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--template-checkpoint',type=Path,default=Path('derived/training/ppo_100k_slot3_20261124_cuda_continue_v4/training/last.pt'))
    p.add_argument('--observations',type=Path,default=Path('derived/verification/ppo_learning_audit_20261125/live/observations.npz'))
    a=p.parse_args();torch.set_num_threads(1);guard=StorageGuard(a.output);guard.check(force=True)
    base=Path('derived/verification/ppo_learning_audit_20261125')
    old=torch.load(a.template_checkpoint,map_location='cpu',weights_only=True)
    description=old['interface']['state_schema'];del old
    original=np.load(a.observations)['observations'][0];template={};cursor=0
    for name,shape in sorted(description['shapes'].items()):
        size=int(np.prod(shape));template[name]=original[cursor:cursor+size].reshape(shape).copy();cursor+=size
    def factory():
        return CleanRLObservationEnv(CleanRLActionEnv(ContextRoom(description,template)),description,history=4,encoder='map_state_v1')
    overrides=dict(total_timesteps=a.steps,num_steps=128,num_minibatches=4,update_epochs=4,learning_rate=2.5e-4,
        gamma=.99,gae_lambda=.95,ent_coef=.01,target_kl=.03,seed=a.seed)
    runtime=Runtime(factory,a.output,overrides,device=a.device,synthetic=True,max_seconds=900)
    runtime.storage_guard=guard;result=runtime.run()
    checkpoint=torch.load(a.output/'last.pt',map_location='cpu',weights_only=True);env=factory()
    boundary=SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space)
    agent=make_agent(upstream_module().Agent,boundary,env.interface);agent.load_state_dict(checkpoint['agent'])
    states=[]
    for context in (0,1):
        env.env.unwrapped.t=context;states.append(env.observation(env.env.unwrapped.observation(),fresh=True))
    with torch.no_grad():
        x=torch.tensor(np.stack(states));prob=agent.actor(x).softmax(-1)
        z=agent.actor[0](x);hidden=agent.actor[1][1](agent.actor[1][0](z))
    report=dict(status=result['status'],synthetic=True,steps=result['steps_this_run'],probabilities=prob.tolist(),
        mean_correct_probability=float(prob.diag().mean()),argmax_accuracy=float((prob.argmax(-1)==torch.arange(2)).float().mean()),
        saturation=float((hidden.abs()>.99).float().mean()),encoder=env.interface['encoder'],interface=env.interface,
        limitation='Immediate-reward contextual task using captured static room features; this is not game completion')
    report['passed']=report['mean_correct_probability']>.60 and report['argmax_accuracy']==1 and report['saturation']<.1
    (a.output/'gate.json').write_text(json.dumps(report,indent=2)+'\n');env.close();print(json.dumps({k:v for k,v in report.items() if k!='interface'}))


if __name__=='__main__':main()
