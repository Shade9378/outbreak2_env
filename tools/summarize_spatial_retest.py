"""Require matching observed trajectories, not only matching terminal outcomes."""
import argparse
import json
from pathlib import Path
from tools.summarize_frozen_speed import compare_traces,summarize


def exact(comparison,length):
    return comparison['common_action_prefix']==length and comparison['first_different_action'] is None and comparison['first_different_observation'] is None and comparison['common_prefix_elapsed_differences']==0 and comparison['common_prefix_maximum_reward_difference']==0 and all(value==0 for value in comparison['common_prefix_maximum_pose_error'].values())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--policy',type=Path,required=True)
    parser.add_argument('--slow-replay',type=Path,required=True);parser.add_argument('--fast-replay',type=Path,required=True);args=parser.parse_args()
    policy=summarize(args.policy);(args.policy/'comparison.json').write_text(json.dumps(policy,indent=2)+'\n')
    controls=[];retry_counts={}
    for label,directory in (('1x',args.slow_replay),('10x',args.fast_replay)):
        report=json.loads((directory/'evaluation.json').read_text());case=report['cases'][0]
        if report['status']!='complete' or report['mode']!='fixed_sequence' or report['training'] is not False or not report['private_process_stopped'] or not case['checkpoint_unchanged'] or not all(report['source_unchanged'].values()):raise ValueError('Incomplete or unsafe replay')
        if case['sha256']!=policy['checkpoint_sha256'] or len(case['episodes'])!=3:raise ValueError('Replay source/count differs')
        events=[json.loads(line) for line in (directory/'trace_00.jsonl').read_text().splitlines()]
        retry_counts[label]=max(p.get('input_publication_misses') or 0 for e in events for p in e.get('phases',[]))
        for trial in range(3):
            steps=[e for e in events if e['kind']=='step' and e['trial']==trial]
            if len(steps)!=80:raise ValueError('Replay must contain eighty decisions')
            controls.append((label,trial,steps))
    fixed=[]
    for label,trial,steps in controls:
        comparison=compare_traces(controls[0][2],steps)
        fixed.append(dict(speed=label,trial=trial,exact=exact(comparison,80),comparison=comparison))
    pairs=[]
    for pair in policy['pairs']:
        length=pair['slow']['decisions']
        pairs.append(dict(seed=pair['seed'],decisions=length,exact=length==pair['fast']['decisions'] and exact(pair['trace_comparison'],length),
            success_equal=pair['slow']['success']==pair['fast']['success'],comparison=pair['trace_comparison']))
    result=dict(training=False,checkpoint_sha256=policy['checkpoint_sha256'],fixed_replays=fixed,
        replay_retry_batches=retry_counts,policy_pairs=pairs,
        observed_variation_resolved=all(row['exact'] for row in fixed+pairs),
        limitation='Exact equality of sampled observations/poses/rewards is not proof of all game memory or arbitrary trajectories')
    (args.policy/'spatial_consistency.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(observed_variation_resolved=result['observed_variation_resolved'],fixed_replays=len(fixed),policy_pairs=len(pairs),replay_retry_batches=retry_counts)))
    if not result['observed_variation_resolved']:raise SystemExit(1)


if __name__=='__main__':main()
