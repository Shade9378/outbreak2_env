"""Replay bounded navigation evidence and isolated value-clipping algebra offline."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard


def events(folder):
    paths=sorted(folder.glob('steps.jsonl*'),key=lambda p:0 if p.name=='steps.jsonl' else int(p.suffix[1:]),reverse=True)
    for path in paths:
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                if row['kind']=='policy_step':yield row


def trajectory(rows):
    counts=Counter();positive=Counter();previous=None;health=None;first_damage=None
    weight=1.;total=shaping=cost=0.;last_action=None;run=longest=0
    for row in rows:
        info=row['info'];terms=info['reward_terms'];action=row['action']
        counts[str(action)]+=1
        if row['reward']>0:positive[str(action)]+=1
        if previous is not None and info['task_distance'] is not None:
            if abs(info['task_distance']-previous)<.001:counts['no_distance_change_'+str(action)]+=1
        previous=info['task_distance']
        hp=info.get('player_health',info.get('diagnostics',{}).get('player_health'))
        if hp is not None and health is not None and hp<health and first_damage is None:
            first_damage=dict(step=row['step'],health=hp,closest=info['task_best_distance'])
        if hp is not None:health=hp
        scale=terms.get('reward_scale',1.)
        total+=weight*row['reward'];shaping+=weight*scale*terms['potential_shaping']
        cost+=weight*scale*terms['navigation_cost'];weight*=info['transition_discount']
        run=run+1 if action==last_action else 1;longest=max(longest,run);last_action=action
    return dict(action_counts=dict(counts),positive_rewards_by_action=dict(positive),
        first_observed_damage=first_damage,longest_same_action_run=longest,
        discounted_return=total,discounted_shaping=shaping,discounted_cost=cost,final_discount=weight,
        caveat='No distance change is not proof of no movement; compact historical logs lack full poses/actions before every state')


def time_prefix(rows,seconds):
    elapsed=total=0.;weight=1.
    for row in rows:
        elapsed+=row['info']['elapsed_reference_units']
        total+=weight*row['reward'];weight*=row['info']['transition_discount']
        if elapsed>=seconds:break
    return dict(elapsed_seconds=elapsed,discounted_return_without_bootstrap=total,
        closest=row['info']['task_best_distance'],steps=row['step'],
        caveat='Counter-boundary overshoot retained; continuing value omitted,not a true action value')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    guard=StorageGuard(args.output);guard.check(force=True)
    torch.set_num_threads(1)
    root=Path('derived/training/reward_credit_resume_20261128')
    checkpoint=torch.load(root/'training/last.pt',map_location='cpu',weights_only=True)
    a=checkpoint['arguments'];agent=upstream_module().Agent(SimpleNamespace(
        single_observation_space=SimpleNamespace(shape=(28,)),single_action_space=SimpleNamespace(n=5)))
    agent.load_state_dict(checkpoint['agent']);agent.eval()
    angle=5376*2*math.pi/65536
    probe=np.tile([0.,0.,0.,math.sin(angle),math.cos(angle),1.,1.],4).astype(np.float32)
    with torch.no_grad():
        x=torch.tensor(probe[None]);probabilities=agent.actor(x).softmax(-1)[0].tolist();value=agent.get_value(x).item()
    old=list(events(Path('derived/training/reward_credit_v2_20261127/training')))
    new=list(events(root/'training'))
    used=[row for row in old if row['step']<=1280]+new
    if len(used)!=2048:raise ValueError('Optimized sample accounting mismatch')
    base_counts=Counter(row['info']['reward_terms']['base'] for row in used)
    comparison={}
    for phase in ('evaluation','extended'):
        grouped=defaultdict(list)
        for row in events(root/phase):grouped[(row['method'],row['trial'])].append(row)
        comparison[phase]={method+':'+str(trial):trajectory(rows) for (method,trial),rows in grouped.items()}
        if phase=='extended':
            for (method,trial),rows in grouped.items():
                comparison[phase][method+':'+str(trial)]['near_60_second_prefix']=time_prefix(rows,60)
    gradient={}
    for clipped in (True,False):
        prediction=torch.tensor([-1.],requires_grad=True);old_value=torch.tensor([0.]);target=torch.tensor([-30.])
        plain=(prediction-target).square()
        bounded=(old_value+(prediction-old_value).clamp(-.2,.2)-target).square()
        loss=.5*(torch.maximum(plain,bounded) if clipped else plain).mean()
        loss.backward();gradient[str(clipped)]=dict(loss=loss.item(),gradient=prediction.grad.item())
    d=3811.6349969487333;phi=.5/(1+d/4000);rho=d/(d+4000);beta=-math.log(.995)
    result=dict(training=False,emulator_used=False,optimized_samples=len(used),base_reward_counts=dict(base_counts),
        checkpoint_settings={key:a[key] for key in ('clip_vloss','clip_coef','vf_coef','max_grad_norm','norm_adv')},
        fixed_reset_anchor_probe=dict(assumed_heading_raw=5376,probabilities=probabilities,value=value,
            conditional_stationary_no_termination_value=-100*(phi+.001*rho/beta),
            caveat='Fixed known reset-anchor input; stationary formula is a counterfactual reward stream,not true game value'),
        isolated_clipping_gradient=gradient,trajectories=comparison,
        limitation='Exact historical per-transition gradients/clipping fractions absent; isolated clipping test proves a mechanism,not exclusive empirical cause')
    guard.check(force=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:value for key,value in result.items() if key!='trajectories'}),flush=True)


if __name__=='__main__':main()
