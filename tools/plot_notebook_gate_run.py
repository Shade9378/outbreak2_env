"""Plot shaped training returns and achieved notebook/gate milestones."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
    rows=[json.loads(line) for line in (args.directory/'training/milestone_episodes.jsonl').read_text().splitlines()]
    if not rows:raise ValueError('No completed episodes to plot')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    episodes=list(range(1,len(rows)+1));returns=[r['return_'] for r in rows]
    axes[0].plot(episodes,returns,color='#2463a8',marker='.',linewidth=1.4)
    failed=[i for i,row in enumerate(rows) if 'restaurant_entry' not in row.get('milestones',[])]
    axes[0].scatter([episodes[i] for i in failed],[returns[i] for i in failed],marker='x',color='#bc3b32',label='No restaurant entry')
    axes[0].set(xlabel='Completed additional episode',ylabel='Shaped training return',title='Training return (not final scenario score)')
    axes[0].legend();axes[0].grid(alpha=.2)
    groups=[rows[i:i+10] for i in range(0,len(rows),10)]
    names=['Restaurant entry','Notebook acquired','Full route']
    for offset,(label,key) in enumerate(zip(names,['restaurant_entry','notebook_acquired','gate_interaction'])):
        counts=[sum(key in row.get('milestones',[]) for row in group) for group in groups]
        positions=[i+(offset-1)*.24 for i in range(len(groups))]
        bars=axes[1].bar(positions,counts,width=.24,label=label)
        axes[1].bar_label(bars,padding=3)
    axes[1].set_xticks(range(len(groups)),[f'{10*i+1}-{min(10*(i+1),len(rows))}' for i in range(len(groups))])
    axes[1].set(xlabel='Additional episode window',ylabel='Episodes achieving milestone',ylim=(0,11))
    axes[1].legend();axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
    fig.suptitle('Notebook/gate PPO continuation - requested 10x, protected save 3')
    target=args.directory/'learning_curves.png';fig.savefig(target,dpi=160);plt.close(fig)
    print(target.resolve())


if __name__=='__main__':main()
