"""Test the production CleanRL bridge on a small learnable contextual task."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from tools.cleanrl_runtime import Runtime,upstream_module


class ContextTask(gym.Env):
    def __init__(self,template=None,context_indices=None,map_indices=None,map_scale=1.,dynamic_only=False):
        self.template=template;self.context_indices=context_indices;self.map_indices=map_indices;self.map_scale=map_scale;self.dynamic_only=dynamic_only
        self.observation_space=spaces.Box(-np.inf,np.inf,(2,) if template is None else template.shape,np.float32)
        self.action_space=spaces.Discrete(2)
        self.interface=dict(task='positive_control_context_v1',features=self.observation_space.shape[0],action_count=2)
        self.t=0

    def observation(self):
        context=np.eye(2,dtype=np.float32)[self.t%2]
        if self.template is None:return context
        observation=np.zeros_like(self.template) if self.dynamic_only else self.template.copy()
        observation[self.map_indices]*=self.map_scale
        for indices in self.context_indices:observation[indices]=context
        return observation

    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self.t=0
        return self.observation(),dict(game_counter=0)

    def step(self,action):
        reward=float(int(action)==self.t%2);self.t+=1
        return self.observation(),reward,self.t==64,False,dict(game_counter=self.t,success=False,failure=False)

    def synchronize(self):return self.observation(),0.,False,False,dict(game_counter=self.t)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--observations',type=Path);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--dynamic-only',action='store_true');a=p.parse_args()
    if bool(a.observations)!=bool(a.checkpoint):p.error('Supply observations and checkpoint together')
    torch.set_num_threads(1)
    overrides=dict(total_timesteps=4096,num_steps=128,num_minibatches=4,update_epochs=4,
        learning_rate=2.5e-4,gamma=.99,gae_lambda=.95,ent_coef=.01,target_kl=.03,seed=1)
    options={};conditions={'simple':1.}
    if a.observations:
        saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True);interface=saved['interface'];del saved
        template=np.load(a.observations)['observations'][0];groups={};cursor=0
        for name,shape in sorted(interface['state_schema']['shapes'].items()):
            size=int(np.prod(shape));groups[name]=(cursor,size);cursor+=size
        offset,length=groups['map'];context=groups['heading_sincos'][0];stride=interface['features']
        options=dict(template=template,context_indices=[[frame*stride+context,frame*stride+context+1] for frame in range(interface['history'])],
            map_indices=[i for frame in range(interface['history']) for i in range(frame*stride+offset,frame*stride+offset+length)])
        conditions={'raw_map':1.,'scaled_map':.015625}
        if a.dynamic_only:options['dynamic_only']=True;conditions={'dynamic_only':1.}
    for condition,scale in conditions.items():
        from tools.storage_guard import StorageGuard
        guard=StorageGuard(a.output);guard.check(force=True)
        factory=lambda:ContextTask(**options,map_scale=scale)
        output=a.output if not a.observations else a.output/condition
        runtime=Runtime(factory,output,overrides,synthetic=True,device='cpu',max_seconds=300)
        runtime.storage_guard=guard
        result=runtime.run();checkpoint=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
        env=factory();boundary=SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space)
        torch.manual_seed(1);initial=upstream_module().Agent(boundary)
        final=upstream_module().Agent(boundary);final.load_state_dict(checkpoint['agent'])
        env.t=0;x0=env.observation();env.t=1;x1=env.observation();x=torch.as_tensor(np.stack([x0,x1]))
        with torch.no_grad():
            before=initial.actor(x).softmax(-1);after=final.actor(x).softmax(-1)
        from tools.audit_ppo_network import activation_report
        report=dict(status=result['status'],condition=condition,map_scale=scale,dimensions=env.observation_space.shape[0],
            decisions=result['steps_this_run'],updates=result['updates_this_run'],
            initial_correct_probability=float(before.diag().mean()),final_correct_probability=float(after.diag().mean()),
            initial_argmax_accuracy=float((before.argmax(-1)==torch.arange(2)).float().mean()),
            final_argmax_accuracy=float((after.argmax(-1)==torch.arange(2)).float().mean()),
            initial_probabilities=before.tolist(),final_probabilities=after.tolist(),
            final_actor_activations=activation_report(final.actor,x),
            limitation=('Synthetic task only; no game objectives or gameplay-performance conclusion follows. Dynamic-only removes all constant nuisance features; it preserves the full input dimensions, changing context, initial weights, rewards, seed and PPO settings. It does not isolate map input alone' if a.dynamic_only else
                        'Synthetic task only; no game objectives or gameplay-performance conclusion follows. Full-size conditions differ only in static map scale and share initial weights, dense rewards, seed and PPO settings'))
        (output/'positive_control.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
        del runtime,checkpoint,initial,final
        import gc
        gc.collect();guard.check(force=True)


if __name__=='__main__':main()
