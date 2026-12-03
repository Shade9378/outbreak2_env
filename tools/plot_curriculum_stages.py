"""Plot documented curriculum experiments separately from frozen evaluations."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'derived/report_figures/curriculum_20261203'
STAGES=[
    ('Restaurant entry','Entry-only PPO; selected retained run',[
        'derived/training/restaurant_entry_20261128/training/summary.json']),
    ('Notebook pickup','Pickup PPO; three checkpoint continuations',[
        'derived/verification/parallel_ppo_curriculum50_20261130/training/summary.json',
        'derived/verification/parallel_ppo_curriculum50b_20261130/training/summary.json',
        'derived/verification/parallel_ppo_curriculum100_20261130/training/summary.json']),
    ('Restaurant exit only','Exit PPO; frozen pickup/read setup policy',[
        'derived/verification/parallel_ppo_frozen_exit_train_retry_20261201/training/summary.json']),
    ('Unified restaurant route','Single-policy PPO after teacher distillation',[
        'derived/verification/parallel_ppo_consolidated_thread_hardware_20261201/analysis/episodes.csv']),
    ('Zoo entry','Current single-policy continuation series',[
        'derived/verification/parallel_ppo_zoo50_supervised_20261202/attempt_01/training/summary.json',
        'derived/verification/parallel_ppo_zoo49_supervised_resume_20261202/attempt_01/training/summary.json',
        'derived/verification/parallel_ppo_zoo47_approved_restart_20261202/attempt_01/training/summary.json',
        'derived/verification/parallel_ppo_zoo41_idle_fixed_20261202/attempt_01/training/summary.json',
        'derived/verification/parallel_ppo_zoo21_one_worker_20261202/attempt_01/training/summary.json'])]


def load_stages():
    stages=[]
    for title,protocol,paths in STAGES:
        episodes=[];sources=[];boundaries=[]
        for relative in paths:
            path=ROOT/relative
            if path.suffix=='.csv':
                with path.open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
            else:rows=json.loads(path.read_text(encoding='utf-8'))['episodes']
            for i,row in enumerate(rows,1):
                success=row['task_success']
                if isinstance(success,str):
                    if success not in ('True','False'):raise ValueError('Unrecognized success flag')
                    success=success=='True'
                reward=float(row['return_']);steps=int(row['steps'])
                if not math.isfinite(reward) or steps<=0:raise ValueError('Invalid episode metrics')
                episodes.append(dict(stage=title,episode=len(episodes)+1,source=relative,source_episode=i,
                    success=int(success),return_=reward,decisions=steps))
            boundaries.append(len(episodes))
            sources.append(dict(path=relative,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),episodes=len(rows)))
        windows=[]
        for start in range(0,len(episodes),10):
            group=episodes[start:start+10]
            windows.append(dict(stage=title,first_episode=start+1,last_episode=start+len(group),n=len(group),
                success_percent=100*statistics.mean(row['success'] for row in group),
                mean_return=statistics.mean(row['return_'] for row in group),
                mean_decisions=statistics.mean(row['decisions'] for row in group)))
        stages.append(dict(title=title,protocol=protocol,episodes=episodes,windows=windows,sources=sources,boundaries=boundaries))
    return stages


def main():
    stages=load_stages();OUT.mkdir(parents=True,exist_ok=True)
    expected=[(29,12),(120,84),(100,53),(60,48),(35,22)]
    assert [(len(s['episodes']),sum(r['success'] for r in s['episodes'])) for s in stages]==expected
    for filename,key in [('episodes.csv','episodes'),('windows.csv','windows')]:
        rows=[row for s in stages for row in s[key]]
        with (OUT/filename).open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    metrics=[('success_percent','Success rate (%)','success_rates'),('mean_return','Mean episode return','returns'),
        ('mean_decisions','Mean decisions per episode','episode_lengths')]
    for metric,ylabel,filename in metrics:
        fig,axes=plt.subplots(3,2,figsize=(13,11),layout='constrained')
        for index,(ax,stage) in enumerate(zip(axes.flat,stages)):
            windows=stage['windows'];x=[w['last_episode'] for w in windows];y=[w[metric] for w in windows]
            ax.plot(x,y,marker='o',linewidth=2,color='#1769aa')
            for boundary in stage['boundaries'][:-1]:ax.axvline(boundary,color='gray',linestyle=':',alpha=.5)
            for w in windows:
                if w['n']<10:ax.annotate(f"n={w['n']}",(w['last_episode'],w[metric]),xytext=(-7,10),textcoords='offset points')
            wins=sum(row['success'] for row in stage['episodes']);count=len(stage['episodes'])
            ax.set_title(f"{chr(65+index)}. {stage['title']} ({wins}/{count} successes)",loc='left',fontweight='bold',pad=24)
            ax.text(0,1.02,stage['protocol'],transform=ax.transAxes,fontsize=9,color='#555555')
            ax.set_xlabel('Completed episode within this experiment');ax.set_ylabel(ylabel)
            ax.set_xlim(0,max(x)+max(3,max(x)*.06));ax.grid(alpha=.2)
            if metric=='success_percent':ax.set_ylim(-5,110)
        notes=axes.flat[-1];notes.axis('off')
        notes.text(0,.95,'How to read these curves',fontweight='bold',fontsize=12)
        notes.text(0,.86,'Non-overlapping 10-episode windows.\nFinal partial windows are labeled with n.\nDotted lines mark checkpoint continuations.\n\nPanels show separate experiments with different\nobjectives and initialization, not one continuous\nfrom-scratch run or exhaustive development history.\n\nTraining outcomes only; frozen evaluations excluded.\nExit-only has frozen pickup/read setup.\nUnified restaurant PPO follows teacher distillation.\n\nAbsolute returns differ across task objectives.\nEntry: selected retained run.\nPickup/zoo: specified continuation series.',va='top',linespacing=1.25,fontsize=9)
        fig.suptitle(f'Curriculum training: {ylabel.lower()}',fontsize=17,fontweight='bold')
        for extension in ('png','svg','pdf'):fig.savefig(OUT/f'{filename}.{extension}',dpi=180)
        plt.close(fig)
    manifest=dict(window=10,final_partial_window_included=True,frozen_evaluation_included=False,
        stages=[{k:v for k,v in s.items() if k!='episodes'} for s in stages],
        caveats=['Selected retained stage experiments, not exhaustive development history',
            'Different goals, initialization and setup policies; do not compare absolute returns between panels',
            'Zoo series includes documented control-handling fixes and resource interruptions'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(OUT),stages=[dict(stage=s['title'],episodes=n,successes=w) for s,(n,w) in zip(stages,expected)])))


if __name__=='__main__':main()
