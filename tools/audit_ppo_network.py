"""Measure activation saturation and input-group effects on saved observations."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard


def activation_report(network,x):
    with torch.inference_mode():
        z1=network[0](x);h1=network[1](z1);z2=network[2](h1);h2=network[3](z2);y=network[4](h2)
    return dict(first_pre_abs_mean=float(z1.abs().mean()),first_pre_abs_max=float(z1.abs().max()),
        first_tanh_abs_gt_099=float((h1.abs()>.99).float().mean()),
        first_tanh_abs_gt_0999999=float((h1.abs()>.999999).float().mean()),
        first_tanh_derivative_mean=float((1-h1.square()).mean()),
        second_tanh_abs_gt_099=float((h2.abs()>.99).float().mean()),output_std_max=float(y.std(0).max()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--observations',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);guard=StorageGuard(a.output);guard.check(force=True)
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True);interface=checkpoint['interface']
    x=torch.as_tensor(np.load(a.observations)['observations'],dtype=torch.float32)
    boundary=SimpleNamespace(single_observation_space=SimpleNamespace(shape=(x.shape[1],)),single_action_space=SimpleNamespace(n=interface['action_count']))
    torch.manual_seed(checkpoint['arguments']['seed']);agent=upstream_module().Agent(boundary)
    before={family:activation_report(getattr(agent,family),x) for family in ('actor','critic')}
    agent.load_state_dict(checkpoint['agent']);shapes=interface['state_schema']['shapes'];stride=interface['features'];groups={};cursor=0
    for name,shape in sorted(shapes.items()):
        length=int(np.prod(shape));indices=[i for frame in range(interface['history']) for i in range(frame*stride+cursor,frame*stride+cursor+length)]
        groups[name]=indices;cursor+=length
    if cursor!=stride:raise ValueError('Schema feature stride mismatch')
    groups_report={}
    with torch.inference_mode():
        for name,indices in groups.items():
            part=x[:,indices];w=agent.actor[0].weight[:,indices]
            contribution=part.mean(0)@w.T
            groups_report[name]=dict(dimensions=len(indices),abs_max=float(part.abs().max()),rms=float(part.square().mean().sqrt()),
                varying_dimensions=int((part.max(0).values-part.min(0).values>1e-7).sum()),
                actor_first_layer_static_contribution_abs_mean=float(contribution.abs().mean()))
    cases={}
    for name,remove in [('full',[]),('zero_map_pixels',['map']),('zero_map',['map','map_bounds','map_valid']),
                        ('zero_enemy',['enemies','enemy_mask']),('zero_doors',['doors','door_valid']),
                        ('zero_items',['items','item_mask']),('zero_player',['player','player_valid','status_bits','status_valid','heading_sincos','virus_percentage'])]:
        modified=x.clone()
        for group in remove:modified[:,groups[group]]=0
        with torch.inference_mode():probs=agent.actor(modified).softmax(-1)
        cases[name]=dict(actor=activation_report(agent.actor,modified),critic=activation_report(agent.critic,modified),
            probability_std_max=float(probs.std(0).max()),probability_mean=probs.mean(0).tolist(),
            argmax_actions=sorted(set(probs.argmax(-1).tolist())))
    for scale in (.25,.0625,.015625):
        modified=x.clone();modified[:,groups['map']]*=scale
        cases['map_scale_'+str(scale)]={family:activation_report(getattr(agent,family),modified) for family in ('actor','critic')}
    from tools.audit_ppo_learning import chain
    chronology=[]
    for folder in chain(a.checkpoint):
        prior=torch.load(folder/'last.pt',map_location='cpu',weights_only=True);agent.load_state_dict(prior['agent'])
        chronology.append(dict(checkpoint=str(folder/'last.pt'),updates=prior['updates'],
            actor=activation_report(agent.actor,x),critic=activation_report(agent.critic,x)))
        del prior
    guard.check(force=True)
    result=dict(samples=len(x),initial_activations=before,groups=groups_report,cases=cases,checkpoint_chronology=chronology,
        limitation='Zeroing fields is an off-distribution network intervention. It identifies a numerical mechanism, not a gameplay-performance or reward-causality experiment')
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(initial=before,cases=cases,
        largest_contributors=sorted(groups_report.items(),key=lambda kv:kv[1]['actor_first_layer_static_contribution_abs_mean'],reverse=True)[:5])))


if __name__=='__main__':main()
