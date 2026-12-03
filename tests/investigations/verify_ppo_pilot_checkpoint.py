"""check a trained semantic PPO checkpoint against its seeded initial weights"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from gymnasium import spaces
from tools.cleanrl_runtime import upstream_module,source


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    checkpoint=torch.load(a.run/'last.pt',map_location='cpu',weights_only=False)
    interface=checkpoint['interface'];summary=json.loads((a.run/'summary.json').read_text())
    if interface['action_encoding']!='semantic_discrete':raise ValueError('Semantic PPO checkpoint required')
    _,name,commit=source(False)
    if (checkpoint['upstream_script'],checkpoint['upstream_commit'])!=(name,commit):raise ValueError('Upstream revision mismatch')
    shape=(interface['features']*interface['history'],)
    env=SimpleNamespace(single_observation_space=spaces.Box(-np.inf,np.inf,shape,np.float32),
                        single_action_space=spaces.Discrete(interface['action_count']))
    torch.manual_seed(checkpoint['arguments']['seed'])
    initial=upstream_module(False).Agent(env).state_dict()
    differences={};finite=True
    for key,value in checkpoint['agent'].items():
        finite=finite and bool(torch.isfinite(value).all())
        delta=value-initial[key];differences[key]=float(delta.abs().max())
    optimizer=checkpoint['optimizer']['state'];steps=[]
    for entry in optimizer.values():
        steps.append(float(entry['step']))
        finite=finite and all(bool(torch.isfinite(v).all()) for v in entry.values() if isinstance(v,torch.Tensor))
    report=dict(status='passed',global_step=checkpoint['global_step'],ppo_updates=checkpoint['updates'],
        finite_parameters_and_optimizer=finite,changed_tensors=sum(v>0 for v in differences.values()),
        max_abs_change=max(differences.values()),optimizer_step_range=[min(steps),max(steps)],
        action_count=interface['action_count'],observation_features=shape[0],
        performance_improvement_verified=False)
    if not finite or not report['changed_tensors'] or min(steps)<=0:raise AssertionError('No finite optimizer/parameter update evidence')
    if checkpoint['global_step']!=summary['steps_this_run']:raise AssertionError('Fresh pilot step count mismatch')
    (a.run/'checkpoint_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
