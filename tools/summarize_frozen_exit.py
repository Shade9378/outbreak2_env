"""Summarize exit-only training without loading Torch or emulator state."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def rows(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args();root=args.run.resolve();out=root/'analysis';out.mkdir(exist_ok=True)
    episodes=rows(root/'training/episodes.jsonl');updates=rows(root/'training/updates.jsonl')
    prefixes=[]
    for path in root.glob('prefix_*.jsonl*'):prefixes.extend(rows(path))
    ready=[row for row in prefixes if row['kind']=='frozen_prefix_ready']
    failed=[row for row in prefixes if row['kind']=='frozen_prefix_attempt_failed']
    windows=[]
    for first in range(0,len(episodes),10):
        group=episodes[first:first+10]
        windows.append(dict(first_episode=first+1,last_episode=first+len(group),episodes=len(group),
            successes=sum(bool(e['task_success']) for e in group),
            mean_return=mean(e['return_'] for e in group),mean_steps=mean(e['steps'] for e in group)))
    summary=dict(episodes=len(episodes),successes=sum(bool(e['task_success']) for e in episodes),
        decisions=sum(e['steps'] for e in episodes),updates=len(updates),windows=windows,
        completed_prefix_handoffs=len(ready),failed_prefix_attempts=len(failed),
        prefix_semantic_decisions_excluded=sum(row['semantic_decisions'] for row in ready),
        prefix_rewards_excluded=sum(row['rewards_excluded'] for row in ready),
        prefix_source_digests=sorted({row['source_policy_digest'] for row in ready}),
        all_prefix_logs_excluded=all(row.get('eligible_for_ppo') is False for row in prefixes),
        all_episodes_exit_only=all(e.get('learning_scope')=='restaurant_exit_only' and
            e.get('frozen_prefix',{}).get('prefix_excluded_from_ppo') for e in episodes),
        successes_have_required_milestones=all({'notebook_acquired','notebook_read_exit','returned_outside'}.issubset(e['task_milestones'])
            for e in episodes if e['task_success']),
        health_values=sorted({e['player_health'] for e in episodes}),
        truncation_reasons=dict(Counter(e['truncation_reason'] for e in episodes)),
        evaluation='Changing-policy training only; no frozen evaluation',
        distance_warning='Episode task_best_distance includes prefix; use exit success/return/length instead')
    for name in ('result','training/curriculum_progress'):
        path=root/f'{name}.json'
        if path.exists():summary[name]=json.loads(path.read_text())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if windows:
        with (out/'windows.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(windows[0]));writer.writeheader();writer.writerows(windows)
    fields=['episode','worker','end_step','success','return','steps','health','virus_percent',
        'prefix_attempts','prefix_decisions_excluded','prefix_seconds']
    with (out/'episodes.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for index,e in enumerate(episodes,1):
            prefix=e.get('frozen_prefix') or {}
            row=dict(episode=index,worker=e.get('worker'),end_step=e['end_step'],success=int(e['task_success']),
                steps=e['steps'],health=e['player_health'],virus_percent=e['player_virus_percent'],
                prefix_attempts=prefix.get('attempts'),prefix_decisions_excluded=prefix.get('semantic_decisions'),prefix_seconds=prefix.get('wall_seconds'))
            row['return']=e['return_'];writer.writerow(row)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x=[w['last_episode'] for w in windows]
        fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True,layout='constrained')
        for ax,values,label in zip(axes,[[100*w['successes']/w['episodes'] for w in windows],
                [w['mean_return'] for w in windows],[w['mean_steps'] for w in windows]],
                ['Qualified exits (%)','Mean exit-only return','Mean learner decisions']):
            ax.plot(x,values,marker='o',linewidth=2);ax.set_ylabel(label);ax.grid(alpha=.25)
        axes[0].set_ylim(-3,103);axes[-1].set_xlabel('Completed episode (non-overlapping 10-episode windows)')
        fig.suptitle('Restaurant exit PPO: frozen pickup/read prefix\nChanging-policy training, one run; no frozen evaluation')
        fig.savefig(out/'learning_curve.png',dpi=160);fig.savefig(out/'learning_curve.svg');plt.close(fig)
    print(json.dumps({key:summary[key] for key in ('episodes','successes','updates','completed_prefix_handoffs','failed_prefix_attempts','windows')}))


if __name__=='__main__':main()
