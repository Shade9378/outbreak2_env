"""Bounded pickup continuation with primary-goal plateau checks and private cleanup."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tools.storage_guard import StorageGuard
from tools.staged_notebook_curriculum import cleanup_private


def progress(chunks):
    best=-1.;flat=0;history=[]
    for row in chunks:
        rate=row['successes']/row['episodes'] if row['episodes'] else 0.
        improved=rate>best;flat=0 if improved else flat+1;best=max(best,rate)
        history.append(dict(episodes=row['episodes'],successes=row['successes'],rate=rate,improved=improved,flat_windows=flat))
    return history,len(history)>=3 and flat>=2


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--speed',type=float,default=10);p.add_argument('--max-seconds',type=float,default=7200)
    p.add_argument('--target-bearing',action='store_true');a=p.parse_args()
    if not 10<=a.episodes<=50 or a.episodes%10:p.error('Use 10..50 episodes in ten-episode windows')
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    source_hash=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    protected=['data/tasks/notebook_pickup.json','src/environment/learning_objective.py','src/environment/notebook_gate.py']
    hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in protected}
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    settings=Path(manifest['application_data_path'])/'inis/PCSX2.ini';before=settings.read_bytes()
    report=dict(status='running',stage='notebook_pickup',source_checkpoint=str(a.checkpoint),source_sha256=source_hash,
        target_episodes=a.episodes,requested_speed=a.speed,lean_navigation=True,native_batch=True,demonstrations=False,
        target_bearing=a.target_bearing,
        plateau_rule='Two consecutive non-improving ten-episode pickup-success windows after the first baseline',chunks=[])
    checkpoint=a.checkpoint;started=time.monotonic();owned=set();child=None
    def persist():
        report['wall_seconds']=time.monotonic()-started
        (a.output/'continuation.json').write_text(json.dumps(report,indent=2)+'\n')
    def track():
        import psutil
        try:
            config=json.loads(Path(manifest['environment_config']).read_text());item=config['owned_process'];proc=psutil.Process(item['pid'])
            if proc.ppid()==child.pid and proc.create_time()==item['created'] and Path(proc.exe()).resolve()==Path(manifest['executable']).resolve():owned.add((item['pid'],item['created']))
        except (OSError,KeyError,ValueError,psutil.Error):pass
    try:
        for name in ('STOP_POLICY','STOP_CURRICULUM'):
            path=Path(name)
            if path.exists():shutil.copyfile(path,a.output/(name+'_previous.txt'));path.unlink()
        persist()
        for index in range(a.episodes//10):
            if Path('STOP_POLICY').exists() or Path('STOP_CURRICULUM').exists():raise KeyboardInterrupt()
            remaining=a.episodes-sum(row['episodes'] for row in report['chunks'])
            if remaining<=0:break
            directory=a.output/f'pickup_{index+1:02d}'
            command=[sys.executable,'tools/project.py','tools.train_curriculum_chunk','--checkpoint',str(checkpoint),
                '--stage','pickup','--episodes',str(min(10,remaining)),'--speed',str(a.speed),'--lean-sampler','--native-batch',
                '--max-seconds',str(min(3600,a.max_seconds-(time.monotonic()-started))),'--output',str(directory)]
            if a.target_bearing:command.append('--target-bearing')
            with directory.with_suffix('.log').open('w') as stream:
                child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
                while child.poll() is None:
                    track();guard.check()
                    if Path('STOP_POLICY').exists() or Path('STOP_CURRICULUM').exists():raise KeyboardInterrupt()
                    if time.monotonic()-started>=a.max_seconds:raise TimeoutError('Continuation wall budget')
                    time.sleep(.2)
            if child.returncode:raise RuntimeError(f'Pickup chunk failed; inspect {directory.with_suffix(".log")}')
            result=json.loads((directory/'result.json').read_text())
            if not result.get('restore_verified') or not result.get('private_process_stopped') or not all(result['source_unchanged'].values()) or not result.get('checkpoint_source_unchanged') or result['training']['resource_stop_reason'] is not None:raise RuntimeError('Chunk safety or restore check failed')
            if not result['sampler']['lean'] or not result['sampler']['native_batch']:raise RuntimeError('Requested sampler was not active')
            if a.target_bearing and not result['sampler']['target_bearing']:raise RuntimeError('Requested target bearing was not active')
            report['target_bearing']=result['sampler']['target_bearing']
            row=dict(directory=str(directory),episodes=result['episodes'],successes=result['successes'],training=result['training'],sampler=result['sampler'])
            report['chunks'].append(row);report['windows'],plateau=progress(report['chunks'])
            checkpoint=directory/'training/last.pt';report['latest_checkpoint']=str(checkpoint)
            if report['windows'][-1]['improved']:
                shutil.copyfile(checkpoint,a.output/'best_training.pt');report['best_training_checkpoint']=str(a.output/'best_training.pt')
            persist()
            if plateau:report['stop_reason']='no_primary_goal_improvement';break
        report.update(status='stopped',stop_reason=report.get('stop_reason','episode_target'))
    except KeyboardInterrupt:report.update(status='stopped',stop_reason='operator_stop')
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if child and child.poll() is None:
            Path('STOP_POLICY').write_text('Notebook supervisor stopping\n')
            try:child.wait(timeout=40)
            except subprocess.TimeoutExpired:cleanup_private(owned);child.terminate();child.wait(timeout=10)
        cleanup_private(owned);settings.write_bytes(before)
        Path('STOP_POLICY').write_text('Notebook continuation ended; explicit resume required\n')
        report['private_settings_restored']=settings.read_bytes()==before
        report['source_checkpoint_unchanged']=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==source_hash
        report['reward_files_unchanged']={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest for name,digest in hashes.items()}
        report['resources']=guard.report();persist();print(json.dumps(report),flush=True)


if __name__=='__main__':main()
