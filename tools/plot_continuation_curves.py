"""Render recorded continuation curves without importing or changing a policy."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys


def rolling(values):
    return [statistics.median(values[max(0,i-9):i+1]) for i in range(len(values))]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--entry',action='store_true',help='Label the strict room-entry curriculum')
    args=parser.parse_args()
    sys.path.append(str(Path('.plotting_deps').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (args.training/'learning_curve.csv').open() as stream:rows=list(csv.DictReader(stream))
    if not rows:raise ValueError('No completed episodes yet')
    metrics=[json.loads(line) for line in (args.training/'updates.jsonl').read_text().splitlines()]
    x=[int(row['episode']) for row in rows]
    values={key:[float(row[key]) for row in rows] for key in ('closest','return','health','virus_percent')}
    goals=[int(row['goal']=='True') for row in rows]
    config_path=args.training/'run_config.json'
    config=json.loads(config_path.read_text()) if config_path.exists() else {}
    entry=args.entry or config.get('environment',{}).get('learning_objective',{}).get('task',{}).get('success_mode')=='room_entry'
    titles=('Entrance distance (diagnostic only)' if entry else 'Closest distance (world units)',
        'Completed entries (rolling rate)' if entry else 'Goal arrivals (rolling rate)',
        'Shaped return','Final HP','Final virus (%)')
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
    for ax,key,title in zip(axes.flat[:5],('closest','goal','return','health','virus_percent'),
                           titles):
        y=values[key] if key!='goal' else goals
        ax.plot(x,y,alpha=.35,marker='.',label='episode')
        smooth=[sum(goals[max(0,i-9):i+1])/len(goals[max(0,i-9):i+1]) for i in range(len(goals))] if key=='goal' else rolling(y)
        ax.plot(x,smooth,label='up to10-episode rolling '+('mean' if key=='goal' else 'median'))
        if key=='closest':ax.axhline(180,color='green',linestyle='--',label='approach radius - not success' if entry else 'goal radius180')
        ax.set(title=title,xlabel='Additional continuation episode');ax.grid(alpha=.25);ax.legend(fontsize=7)
    ax=axes.flat[5];ax.plot([row['update'] for row in metrics],[row['entropy'] for row in metrics],color='purple',label='entropy')
    other=ax.twinx();other.plot([row['update'] for row in metrics],[row['value_loss'] for row in metrics],color='orange',alpha=.7,label='value loss')
    ax.set(title='Optimizer diagnostics',xlabel='Lifetime update',ylabel='Entropy');other.set_ylabel('Value loss')
    ax.grid(alpha=.25);ax.legend(loc='upper left',fontsize=7);other.legend(loc='upper right',fontsize=7)
    fig.suptitle(('Restaurant entry curriculum' if entry else 'V4 checkpoint continuation')+' - training curves, not frozen evaluation',fontsize=13)
    fig.savefig(args.training/'learning_curves.png',dpi=140)
    fig.savefig(args.training/'learning_curves.svg')
    plt.close(fig)
    print(json.dumps(dict(episodes=len(rows),image=str(args.training/'learning_curves.png'))))


if __name__=='__main__':main()
