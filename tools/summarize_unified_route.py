"""Whole-route single-policy training evidence and reproducible curves."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);parser.add_argument('--plot',action='store_true')
    parser.add_argument('--previous-run',type=Path,action='append',default=[])
    args=parser.parse_args();root=args.run.resolve();out=root/'analysis';out.mkdir(exist_ok=True)
    def goal_for(source):
        return json.loads((source/'worker_0/environment.local.json').read_text())['learning_objective']['task']['success_mode']
    goal=goal_for(root);protocol='unified_save3_to_'+goal
    required={'restaurant_entry','notebook_acquired','notebook_read_exit','returned_outside'}
    if goal=='zoo_entry':required|={'gate_interaction','zoo_entry'}
    episodes=[];updates=[];windows=[];segments=[]
    for source in [p.resolve() for p in args.previous_run]+[root]:
        if goal_for(source)!=goal:raise ValueError('Do not combine different curriculum terminal objectives')
        rows=read_rows(source/'training/episodes.jsonl');first=len(episodes)+1
        episodes.extend(dict(row,source_run=source.name) for row in rows)
        path=source/'training/updates.jsonl';before=len(updates)
        for segment in (Path(str(path)+'.2'),Path(str(path)+'.1'),path):updates.extend(read_rows(segment))
        segments.append(dict(run=str(source),episodes=len(rows),exits=sum('returned_outside' in e.get('task_milestones',[]) for e in rows),
            first_episode=first if rows else None,last_episode=len(episodes) if rows else None,updates=len(updates)-before))
    for start in range(0,len(episodes),10):
        group=episodes[start:start+10];counts=Counter(name for e in group for name in e.get('task_milestones',[]))
        windows.append(dict(first_episode=start+1,last_episode=start+len(group),episodes=len(group),
            entries=counts['restaurant_entry'],pickups=counts['notebook_acquired'],reads=counts['notebook_read_exit'],
            exits=counts['returned_outside'],gate_interactions=counts['gate_interaction'],zoo_entries=counts['zoo_entry'],
            successes=sum(bool(e['task_success']) for e in group),mean_return=mean(e['return_'] for e in group),mean_steps=mean(e['steps'] for e in group)))
    summary=dict(protocol=protocol,goal=goal,episodes=len(episodes),exits=sum('returned_outside' in e.get('task_milestones',[]) for e in episodes),
        successes=sum(bool(e['task_success']) for e in episodes),zoo_entries=sum('zoo_entry' in e.get('task_milestones',[]) for e in episodes),
        updates=len(updates),windows=windows,all_episodes_single_policy=all(e.get('learning_scope')==protocol and not e.get('frozen_prefix') for e in episodes),
        successes_have_required_milestones=all(required.issubset(e['task_milestones']) for e in episodes if e['task_success']),
        health_values=sorted({e['player_health'] for e in episodes}),truncation_reasons=dict(Counter(e['truncation_reason'] for e in episodes)),
        evaluation='Changing-policy training only; no frozen evaluation',segments=segments)
    for name in ('result','training/curriculum_progress'):
        path=root/f'{name}.json'
        if path.exists():summary[name]=json.loads(path.read_text())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if windows:
        with (out/'windows.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(windows[0]));writer.writeheader();writer.writerows(windows)
    with (out/'episodes.csv').open('w',newline='') as stream:
        fields=['episode','source_run','worker','end_step','steps','return_','task_success','player_health','player_virus_percent','truncation_reason']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for index,e in enumerate(episodes,1):writer.writerow(dict({key:e.get(key) for key in fields},episode=index))
    if args.plot and windows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True,layout='constrained');x=[w['last_episode'] for w in windows]
        milestones=[('entries','Entry'),('pickups','Pickup'),('reads','Read/close'),('exits','Qualified exit')]
        if goal=='zoo_entry':milestones.extend([('gate_interactions','Gate unlock'),('zoo_entries','Zoo entry')])
        for key,label in milestones:
            axes[0].plot(x,[100*w[key]/w['episodes'] for w in windows],marker='o',label=label)
        axes[0].set_ylim(-3,103);axes[0].set_ylabel('Milestone success (%)');axes[0].legend()
        axes[1].plot(x,[w['mean_return'] for w in windows],marker='o');axes[1].set_ylabel('Mean whole-route return')
        axes[2].plot(x,[w['mean_steps'] for w in windows],marker='o');axes[2].set_ylabel('Mean decisions')
        axes[2].set_xticks(x,[f"{w['first_episode']}-{w['last_episode']}\n(n={w['episodes']})" for w in windows])
        axes[2].set_xlabel('Completed episode window')
        for ax in axes:ax.grid(alpha=.25)
        for segment in segments[:-1]:
            if segment['last_episode']:
                for ax in axes:ax.axvline(segment['last_episode'],color='gray',linestyle=':',alpha=.5)
        fig.suptitle(f'Unified {goal} route PPO\nOne actor from save 3; changing-policy training, no frozen evaluation')
        fig.savefig(out/'learning_curve.png',dpi=160);fig.savefig(out/'learning_curve.svg');plt.close(fig)
    print(json.dumps({key:summary[key] for key in ('episodes','exits','successes','zoo_entries','updates','windows','all_episodes_single_policy')}))


if __name__=='__main__':main()
