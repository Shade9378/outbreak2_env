"""Run guarded PPO followed by matched-budget random-policy comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--steps',type=int,default=100000)
    parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--commit-growth-gib',type=float,default=.5)
    parser.add_argument('--commit-headroom-mib',type=float,default=512)
    a=parser.parse_args()
    if a.output.exists():parser.error('Experiment output already exists')
    if a.steps<128 or a.episodes<1:parser.error('Positive episodes and at least128 steps required')
    from tools.storage_guard import StorageGuard
    guard=StorageGuard(a.output,max_commit_growth=a.commit_growth_gib*1024**3,
        min_commit_headroom=a.commit_headroom_mib*1024**2);guard.check(force=True)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    config=json.loads(Path(manifest['environment_config']).read_text())
    base_updates=0;base_step=0
    if a.resume:
        if not a.resume.is_file():parser.error('Resume checkpoint missing')
        prior=json.loads((a.resume.parent/'summary.json').read_text())
        base_updates=prior['checkpoint_saved_updates'];base_step=prior['checkpoint_saved_step']
        if base_updates is None or base_step is None:parser.error('Resume requires a recorded durable checkpoint')
    target_steps=((a.steps+127)//128)*128
    remaining_steps=target_steps-base_updates*128
    if remaining_steps<=0:parser.error('Requested total budget already reached')
    child_env=dict(os.environ,PCSX_RL_COMMIT_GROWTH_GIB=str(a.commit_growth_gib),PCSX_RL_COMMIT_HEADROOM_MIB=str(a.commit_headroom_mib))
    if config['reset']['slot']!=3 or config.get('input_backend')!='local_shared':raise ValueError('Require private local input and slot3')
    a.output.mkdir(parents=True)
    state=dict(status='running',stage='training',requested_steps=a.steps,effective_steps=((a.steps+127)//128)*128,
        fresh_training=a.resume is None,resume_checkpoint=str(a.resume) if a.resume else None,
        base_checkpoint_updates=base_updates,base_checkpoint_step=base_step,remaining_training_decisions=remaining_steps,
        discarded_partial_rollout_decisions=base_step-base_updates*128,
        expected_final_checkpoint_step=base_step+remaining_steps,
        memory_guard=dict(commit_growth_gib=a.commit_growth_gib,commit_headroom_mib=a.commit_headroom_mib,
            min_system_free_gib=5,min_output_free_gib=2),
        seed=1,device=a.device,eval_episodes_per_method=a.episodes,started_unix=time.time(),
        reset_slot=3,source_settings_sha256=hashlib.sha256(Path(manifest['source_settings']).read_bytes()).hexdigest(),
        source_save_sha256=hashlib.sha256(Path(manifest['source_save']).read_bytes()).hexdigest())
    def save():
        temp=a.output/'experiment.json.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(a.output/'experiment.json')
    save()
    project=str(Path(__file__).with_name('project.py'))
    try:
        if sys.platform=='win32':
            import ctypes
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):raise OSError('Could not request temporary sleep prevention')
        train=[sys.executable,project,'tools.train_session','--steps',str(remaining_steps),'--output',str(a.output/'training'),
            '--device',a.device,'--speed','100','--reward-mode','outcome','--action-set','semantic','--observation-mode','state',
            '--rollout-steps','128','--epochs','4','--max-seconds','21600']
        if a.resume:train.extend(['--resume',str(a.resume)])
        with (a.output/'training_console.log').open('w') as log:
            result=subprocess.run(train,stdout=log,stderr=subprocess.STDOUT,env=child_env)
        summary_path=a.output/'training/summary.json'
        summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
        state['training_summary']=summary
        if result.returncode or summary.get('status')!='complete' or summary.get('steps_this_run')!=remaining_steps:
            raise RuntimeError('Training did not complete its budget; preserve checkpoint and inspect training_console.log/summary.json; comparison not run')
        state['stage']='evaluation';save()
        evaluate=[sys.executable,project,'tools.compare_live_policies','--checkpoint',str(a.output/'training/last.pt'),
            '--output',str(a.output/'evaluation'),'--episodes',str(a.episodes),'--speed','100']
        with (a.output/'evaluation_console.log').open('w') as log:
            result=subprocess.run(evaluate,stdout=log,stderr=subprocess.STDOUT,env=child_env)
        evaluation_path=a.output/'evaluation/evaluation.json'
        evaluation=json.loads(evaluation_path.read_text()) if evaluation_path.exists() else {}
        state['evaluation']=evaluation
        if result.returncode or evaluation.get('status')!='complete':raise RuntimeError('Comparison incomplete; inspect evaluation report')
        state['original_settings_unchanged']=hashlib.sha256(Path(manifest['source_settings']).read_bytes()).hexdigest()==state['source_settings_sha256']
        state['original_slot3_unchanged']=hashlib.sha256(Path(manifest['source_save']).read_bytes()).hexdigest()==state['source_save_sha256']
        state['status']='complete';state['stage']='finished'
    except BaseException as exc:
        state['status']='stopped' if isinstance(exc,KeyboardInterrupt) else 'failed'
        state['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if sys.platform=='win32':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        state['finished_unix']=time.time();save()
        Path('documentation/ppo_100k_latest_status.json').write_text(json.dumps(state,indent=2)+'\n')


if __name__=='__main__':main()
