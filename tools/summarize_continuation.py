"""Summarize completed continuation and evaluation artifacts without running a policy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def episode_stats(rows):
    distances=[row.get('task_best_distance',row.get('best_distance')) for row in rows]
    distances=[value for value in distances if value is not None]
    goals=[row for row in rows if row.get('task_success')]
    return dict(episodes=len(rows),arrivals=len(goals),
        native_failures=sum(bool(row.get('failure')) for row in rows),
        final_hp_at_most_one=sum(row.get('player_health',row.get('terminal_player_health')) is not None and
            row.get('player_health',row.get('terminal_player_health'))<=1 for row in rows),
        positive_hp_arrivals=sum((row.get('player_health',row.get('terminal_player_health')) or 0)>0 for row in goals),
        median_closest=statistics.median(distances) if distances else None,
        mean_closest=statistics.mean(distances) if distances else None,
        best_closest=min(distances) if distances else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    training=args.run/'training'
    episodes=read_rows(training/'episodes.jsonl')
    updates=read_rows(training/'updates.jsonl')
    memory=read_rows(training/'memory_samples.jsonl')
    result=json.loads((args.run/'result.json').read_text())
    if result.get('status')=='running':raise ValueError('Wait for training to finish')
    summary=dict(result=result,training=episode_stats(episodes),windows=[],evaluations={})
    for start in range(0,len(episodes),10):
        summary['windows'].append(dict(start_episode=start+1,**episode_stats(episodes[start:start+10])))
    fields=('entropy','value_loss','explained_variance','optimization_actor_gradient_norm_mean',
        'optimization_critic_gradient_norm_mean','optimization_joint_grad_clip_scale_mean')
    summary['optimizer']={field:dict(first=updates[0].get(field),last=updates[-1].get(field),
        median=statistics.median(row[field] for row in updates if row.get(field) is not None)) for field in fields}
    summary['optimizer']['action_counts']={str(action):sum(row.get(f'action_{action}_count',0) for row in updates) for action in range(5)}
    counts=Counter();failed_actions=Counter();steps=[];blocked=0;low_hp=0
    for path in training.glob('steps.jsonl*'):
        for row in read_rows(path):
            if row.get('kind')!='policy_step':continue
            steps.append(row['step']);counts[row['action']]+=1
            info=row.get('info',{});diagnostics=info.get('diagnostics',{})
            hp=info.get('player_health',diagnostics.get('player_health'))
            low_hp+=hp is not None and hp<=1
            blocked+=bool(info.get('control_blocked',diagnostics.get('control_blocked',False)))
            feedback=info.get('navigation_feedback',[])
            if len(feedback)==11 and feedback[-1] and feedback[8]:failed_actions[row['action']]+=1
    summary['retained_step_diagnostics']=dict(records=len(steps),first_step=min(steps),last_step=max(steps),
        action_counts=dict(counts),hp_at_most_one=low_hp,control_blocked=blocked,
        actions_with_failed_forward_outcome=dict(failed_actions),
        caveat='Rotating log coverage only; feedback describes outcome of this action, not proof of collision')
    summary['resources']=dict(peak_trainer_private_bytes=max(row['trainer']['peak_process_private_bytes'] for row in memory),
        peak_emulator_private_bytes=max(row['emulator']['private_bytes'] for row in memory),
        max_commit_limit_growth_bytes=max(row['trainer']['commit_limit_growth_bytes'] for row in memory),
        min_commit_available_bytes=min(row['trainer']['last_snapshot']['memory']['commit_available'] for row in memory))
    for folder in ('source_evaluation','final_evaluation','greedy_diagnostic'):
        path=args.run/folder/'evaluation.json'
        if not path.exists():continue
        evaluation=json.loads(path.read_text())
        summary['evaluations'][folder]=dict(status=evaluation['status'],
            methods={method:episode_stats([row for row in evaluation['episodes'] if row['method']==method])
                for method in sorted({row['method'] for row in evaluation['episodes']})})
    (args.run/'analysis_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key not in ('result','retained_step_diagnostics')},indent=2))


if __name__=='__main__':main()
