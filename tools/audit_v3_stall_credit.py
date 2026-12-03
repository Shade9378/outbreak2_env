"""Join recorded poses and PPO credit at the frozen forward stall without gameplay."""
import argparse
from collections import Counter,deque,defaultdict
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace
import numpy as np
import torch
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard


def events(folder):
    paths=sorted(folder.glob('steps.jsonl*'),key=lambda p:0 if p.name=='steps.jsonl' else int(p.suffix[1:]),reverse=True)
    for path in paths:
        with path.open() as stream:
            for line in stream:yield json.loads(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    guard=StorageGuard(args.output);guard.check(force=True);torch.set_num_threads(1)
    root=Path('derived/training/restaurant_v3_20261128')
    saved=torch.load(root/'training/last.pt',map_location='cpu',weights_only=True)
    agent=upstream_module().Agent(SimpleNamespace(single_observation_space=SimpleNamespace(shape=(28,)),
                                                single_action_space=SimpleNamespace(n=5)))
    agent.load_state_dict(saved['agent']);agent.eval()
    history=deque(maxlen=4);rows={};credits={}
    for row in events(root/'training'):
        if row['kind']=='episode_reset':
            history.clear();history.extend([row['navigation_pose']]*4)
        elif row['kind']=='policy_step':
            before=np.asarray(history[-1]);state=np.asarray(history).flatten()
            after=np.asarray(row['navigation_pose'])
            rows[row['step']]=dict(event=row,before=before,after=after,state=state,
                displacement=float(np.linalg.norm((after-before)[[0,2]])*1000))
            history.append(row['navigation_pose'])
        elif row['kind']=='credit_assignment':credits[row['step']]=row
    if len(rows)!=2048 or set(rows)!=set(credits):raise ValueError('Incomplete pose/credit join')
    error=max(float(np.max(np.abs(row['before']-credits[key]['navigation_pose']))) for key,row in rows.items())
    if error>1e-6:raise ValueError('Credit state does not match recorded before-pose')
    greedy=[row for row in events(root/'extended') if row.get('method')=='ppo_argmax']
    stall=np.asarray(greedy[-1]['navigation_pose'])
    stall_state=np.asarray([row['navigation_pose'] for row in greedy[-4:]],np.float32).flatten()
    with torch.no_grad():
        x=torch.tensor(stall_state[None]);p=agent.actor(x).softmax(-1)[0].tolist();value=agent.get_value(x).item()
    by_update=defaultdict(list)
    for key,credit in credits.items():by_update[credit['update']].append(credit['raw_advantage'])
    centers={key:(statistics.mean(a),statistics.pstdev(a)) for key,a in by_update.items()}
    groups=defaultdict(list)
    coverage={}
    for radius in (25,100,250):
        selected=[key for key,row in rows.items() if np.linalg.norm((row['before']-stall)[[0,2]])*1000<=radius]
        coverage[str(radius)]=dict(samples=len(selected),actions=dict(Counter(str(rows[key]['event']['action']) for key in selected)),
            updates=sorted({credits[key]['update'] for key in selected}))
    for key,row in rows.items():
        e=row['event'];credit=credits[key]
        near=np.linalg.norm((row['before']-stall)[[0,2]])*1000<=100
        name=('near_stall_' if near else 'elsewhere_')+str(e['action'])
        center,std=centers[credit['update']]
        groups[name].append(dict(step=key,update=credit['update'],raw_advantage=credit['raw_advantage'],
            rollout_centered_advantage=(credit['raw_advantage']-center)/(std+1e-8),reward=e['reward'],
            displacement=row['displacement'],health=e['info'].get('player_health')))
        if e['action']==1 and row['displacement']<.5:
            groups['blocked_forward'].append(groups[name][-1])
    summary={name:dict(count=len(group),raw_advantage_mean=statistics.mean(r['raw_advantage'] for r in group),
        rollout_centered_mean=statistics.mean(r['rollout_centered_advantage'] for r in group),
        positive_centered=sum(r['rollout_centered_advantage']>0 for r in group),
        mean_displacement=statistics.mean(r['displacement'] for r in group)) for name,group in groups.items()}
    result=dict(training=False,emulator_used=False,pose_credit_join_max_error=error,
        stall_pose=stall.tolist(),stall_probabilities=p,stall_value=value,coverage=coverage,groups=summary,
        nearest_training_pose_world_units=min(float(np.linalg.norm((row['before']-stall)[[0,2]])*1000) for row in rows.values()),
        forward_margin_over_best_turn=p[1]-max(p[2],p[3]),
        coverage_warning='no training before-poses within100 world units' if not coverage['100']['samples'] else None,
        near_stall_records={key:group for key,group in groups.items() if key.startswith('near_stall')},
        caveat='Rollout-centered advantages are a proxy,not exact shuffled-minibatch normalization; final policy differs from behavior at each update')
    guard.check(force=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:value for key,value in result.items() if key!='near_stall_records'}),flush=True)


if __name__=='__main__':main()
