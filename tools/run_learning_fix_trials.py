"""Run matched, bounded sparse/potential navigation calibration trials."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tools.storage_guard import StorageGuard


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1024);p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--task',type=Path,default=Path('derived/verification/ppo_learning_audit_20261125/navigation_v1/task.json'))
    a=p.parse_args()
    if not a.task.is_file():p.error('Run check_navigation_gate and supply its task.json with --task')
    if a.steps<128 or a.steps%128 or a.episodes<1:p.error('Whole 128-step rollouts and positive episode count required')
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    state=dict(status='running',stage='starting',protocol=dict(training_steps_per_arm=a.steps,episodes_per_condition=a.episodes,
        seed=1,conditions=['ppo_sample','ppo_argmax','random'],device=a.device,reset_slot=3,
        task=str(a.task),
        arms=dict(sparse=0.,potential=.25),limitation='Nearby-location calibration only; one training seed; not a full-scenario reward ablation'),arms={})
    def save():
        temporary=a.output/'trial.json.tmp';temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(a.output/'trial.json')
    project=str(Path('tools/project.py').resolve());started=time.monotonic()
    try:
        for name,scale in state['protocol']['arms'].items():
            guard.check(force=True);folder=a.output/name;folder.mkdir()
            state['stage']=name+'_training';save()
            command=[sys.executable,project,'tools.train_session','--steps',str(a.steps),'--output',str(folder/'training'),
                '--device',a.device,'--speed','100','--reward-mode','outcome','--action-set','semantic','--observation-mode','state',
                '--objective-potential',str(scale),'--navigation-task',state['protocol']['task'],'--max-seconds','900']
            with (folder/'training_console.log').open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1000)
            summary=json.loads((folder/'training/summary.json').read_text())
            state['arms'][name]=dict(training=summary);save()
            if result.returncode or summary['status']!='complete' or summary['steps_this_run']!=a.steps:raise RuntimeError(name+' training did not complete; preserve results and inspect guard/error')
            state['stage']=name+'_evaluation';save()
            command=[sys.executable,project,'tools.compare_live_policies','--checkpoint',str(folder/'training/last.pt'),
                '--output',str(folder/'evaluation'),'--episodes',str(a.episodes),'--ppo-mode','both','--max-decisions','64','--max-seconds','900','--speed','100']
            with (folder/'evaluation_console.log').open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1000)
            report=json.loads((folder/'evaluation/evaluation.json').read_text());state['arms'][name]['evaluation']=report;save()
            if result.returncode or report['status']!='complete':raise RuntimeError(name+' comparison incomplete')
        state.update(status='complete',stage='finished')
    except BaseException as exc:state.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        state['wall_seconds']=time.monotonic()-started
        state['source_unchanged']={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()}
        save()


if __name__=='__main__':main()
