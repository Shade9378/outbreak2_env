"""Audit bounded turning-comparison logs without an emulator or optimization."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics


def audit(root):
    result={}
    for arm in ('turn4','turn8'):
        training=root/arm/'training'
        counts=Counter();rewards=[];errors=[];durations=[];max_identity_error=0.;rollout_seconds=Counter()
        for path in training.glob('steps.jsonl*'):
            with path.open() as stream:
                for line in stream:
                    row=json.loads(line)
                    if row['kind']!='policy_step':continue
                    info=row['info'];terms=info['reward_terms']
                    counts['steps']+=1
                    counts['goal_rewards']+=int(info['task_success'])
                    counts['zero_base_rewards']+=int(terms['base']==0)
                    counts['zero_shaping']+=int(terms['potential_shaping']==0)
                    counts['action_'+str(row['action'])]+=1
                    expected=(terms['discounted_base']+terms['potential_shaping']+terms['navigation_cost'])*terms.get('reward_scale',1.)
                    max_identity_error=max(max_identity_error,abs(row['reward']-expected))
                    rewards.append(abs(row['reward']));durations.append(info['elapsed_reference_units'])
                    rollout_seconds[(row['step']-1)//128]+=info['elapsed_reference_units']
        updates=[json.loads(line) for line in (training/'updates.jsonl').read_text().splitlines()]
        errors=[row['td_error_abs_mean'] for row in updates]
        mean_reward=statistics.mean(rewards)
        result[arm]=dict(counts=dict(counts),reward_identity_max_error=max_identity_error,
            mean_abs_step_reward=mean_reward,mean_rollout_abs_td_error=statistics.mean(errors),
            td_error_to_reward_ratio=statistics.mean(errors)/mean_reward,
            mean_game_seconds_per_decision=statistics.mean(durations),
            mean_abs_rollout_value=statistics.mean(abs(row['rollout_value_mean']) for row in updates),
            final_logged_minibatch_entropy=updates[-1]['entropy'],uniform_entropy=math.log(5),
            final_explained_variance=updates[-1]['explained_variance'],
            mean_rollout_end_trace_weight=statistics.mean((.95*.97)**v for v in rollout_seconds.values()),
            caveat='Aggregate error/reward ratio is not a measured causal signal-to-noise ratio; original per-transition values/advantages were not retained')
    result['credit_decay']={str(gamma):{str(seconds):dict(goal_weight=gamma**seconds,
        gae_trace_weight=(gamma*lam)**seconds) for seconds in (30,60,120)}
        for gamma,lam in ((.95,.97),(.995,.995))}
    result['training']=False
    result['runtime_used']=False
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('derived/training/turn_comparison_20261127'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.source)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
