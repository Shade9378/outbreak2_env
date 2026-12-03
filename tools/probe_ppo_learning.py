"""Synthetic learning gates using the same pinned PPO integration, no emulator."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from tools.cleanrl_runtime import Runtime,upstream_module
from tools.storage_guard import StorageGuard


class Probe(gym.Env):
    def __init__(self,kind):
        self.kind=kind;self.action_space=spaces.Discrete(5);self.observation_space=spaces.Box(-np.inf,np.inf,(28,),np.float32)
        self.interface=dict(encoder='legacy',probe=kind,action_count=5,history=4,synthetic=True);self.closed=False
    def observation(self):
        return np.tile(np.array([0,0,self.progress*.1,math.sin(.515),math.cos(.515),1,1],np.float32),4)
    def reset(self,**kwargs):
        self.progress=0;self.steps=0;self.tick=0
        return self.observation(),dict(game_counter=0)
    def step(self,action):
        before=500-self.progress*100;duration=(4,12,4,4,7)[int(action)];self.tick+=duration;self.steps+=1
        if self.kind=='chain' and action==1:self.progress+=1
        success=bool(action==1) if self.kind=='bandit' else self.progress>=4
        term=self.kind=='bandit' or success;trunc=self.steps>=128 and not term
        dt=duration/30;g=.95**dt;after=500-self.progress*100
        cost=0. if self.kind=='bandit' else -.001*(1-g)/-math.log(.95)*(before/(before+4000)+after/(after+4000))/2
        info=dict(game_counter=self.tick,total_elapsed_updates=duration,transition_discount=g,elapsed_reference_units=dt,
            task_success=success,success=False,failure=False,task_best_distance=after,diagnostics=dict(synthetic=True,terminal_signals_verified=False))
        if trunc:info['truncation_reason']='probe_horizon'
        return self.observation(),float(g*success+cost),term,trunc,info
    def synchronize(self):return self.observation(),0.,False,False,dict(total_elapsed_updates=0,game_counter=self.tick)
    def close(self):self.closed=True


def evaluate(agent,kind):
    env=Probe(kind);rng=np.random.default_rng(20261201);rows=[]
    for method in ('argmax','random'):
        for trial in range(40):
            obs,_=env.reset();reward=0.
            for step in range(128):
                if method=='random':action=int(rng.integers(5))
                else:
                    with torch.no_grad():action=int(agent.actor(torch.tensor(obs[None])).argmax(1).item())
                obs,r,term,trunc,info=env.step(action);reward+=r
                if term or trunc:break
            rows.append(dict(method=method,success=info['task_success'],steps=step+1,reward=reward))
    obs,_=env.reset()
    with torch.no_grad():probabilities=agent.actor(torch.tensor(obs[None])).softmax(-1)[0].tolist()
    env.close();return dict(initial_state_probabilities=probabilities,episodes=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    results={}
    for kind in ('bandit','chain'):
        boundary=SimpleNamespace(single_observation_space=spaces.Box(-np.inf,np.inf,(28,),np.float32),single_action_space=spaces.Discrete(5))
        torch.manual_seed(1);initial=upstream_module().Agent(boundary);before=evaluate(initial,kind);del initial
        runtime=Runtime(lambda:Probe(kind),a.output/kind,dict(total_timesteps=4096,num_steps=128,num_minibatches=4,update_epochs=4,
            learning_rate=.0003,gamma=.95,gae_lambda=.97,ent_coef=.002,anneal_lr=False,seed=1),device='cpu',synthetic=True,max_seconds=300,
            run_config=dict(diagnostic=True,task=kind,not_game_performance=True))
        runtime.storage_guard=guard;summary=runtime.run();after=evaluate(runtime.namespace['agent'],kind)
        results[kind]=dict(training_status=summary['status'],before=before,after=after,learning_gate_passed=after['initial_state_probabilities'][1]>.8)
        del runtime
    guard.check(force=True)
    result=dict(synthetic=True,game_training=False,library='Pinned CleanRL PPO',steps_per_probe=4096,results=results,
        limitation='Chain actions other than forward are no-ops; these gates test optimizer/credit integration, not tank geometry or hidden animation state')
    (a.output/'probes.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:dict(passed=v['learning_gate_passed'],before=v['before']['initial_state_probabilities'],after=v['after']['initial_state_probabilities']) for k,v in results.items()}))


if __name__=='__main__':main()
