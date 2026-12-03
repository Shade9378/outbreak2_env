"""Replay logged V4 histories through a frozen actor without starting an emulator."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import torch
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    guard=StorageGuard(args.output);guard.check(force=True)
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    interface=saved['interface'];frames=interface['history'];width=interface['features']
    if width!=18 or not interface.get('navigation_feedback'):raise ValueError('V4 feedback interface required')
    rows=[json.loads(line) for line in args.log.open()]
    rows=[row for row in rows if row.get('kind')=='policy_step']
    if len({(row.get('method'),row.get('trial')) for row in rows})!=1:raise ValueError('One greedy trial required')
    boundary=SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf,np.inf,(frames*width,),np.float32),
        single_action_space=gym.spaces.Discrete(5))
    agent=make_agent(upstream_module(False).Agent,boundary,interface)
    agent.load_state_dict(saved['agent']);agent.eval()
    history=[];records=[]
    for index,row in enumerate(rows[:-1]):
        history.append(row['navigation_pose']+row['info']['navigation_feedback'])
        if len(history)<frames:continue
        following=rows[index+1]
        if following['step']!=row['step']+1:raise ValueError('Nonconsecutive trace')
        with torch.inference_mode():
            probabilities=agent.actor(torch.tensor(np.asarray(history[-frames:],np.float32).reshape(1,-1))).softmax(-1)[0]
        records.append(dict(input_for_step=following['step'],probabilities=probabilities.tolist(),
            predicted_argmax=int(probabilities.argmax()),observed_action=following['action'],
            forward_no_motion=bool(row['info']['navigation_feedback'][8]),
            feedback_valid=bool(row['info']['navigation_feedback'][10])))
    mismatches=sum(row['predicted_argmax']!=row['observed_action'] for row in records)
    if mismatches:raise ValueError(f'Reconstructed history differs from observed greedy choices: {mismatches}')
    blocked=[row for row in records if row['forward_no_motion'] and row['feedback_valid']]
    result=dict(policy_actions=dict(Counter(row['action'] for row in rows)),
        replayed_inputs=len(records),replay_argmax_mismatches=mismatches,valid_prior_failed_forward_inputs=len(blocked),
        failed_forward_argmax=dict(Counter(row['predicted_argmax'] for row in blocked)),
        failed_forward_mean_probabilities=np.mean([row['probabilities'] for row in blocked],axis=0).tolist() if blocked else None,
        examples=[blocked[index] for index in sorted({0,len(blocked)//2,len(blocked)-1})] if blocked else [],
        action_order=['wait','forward','left','right','interact'],
        limitation='Post-step logs reconstruct subsequent inputs only; failed motion does not identify collision cause')
    guard.check(force=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
