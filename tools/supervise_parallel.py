"""resume one guarded PPO job when sustained headroom is enough"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
from tools.episode_budget import episode_progress
from tools.storage_guard import windows_memory,GIB

ROOT=Path(__file__).resolve().parents[1]
MEMORY_RESERVE=6*GIB
RESOURCE_REASONS=('Windows memory headroom','Physical RAM reserve','Prelaunch RAM reserve','Insufficient free disk space reserve')


def headroom_ready(memory,baseline_limit,max_growth):
    if memory is None:raise RuntimeError('Windows memory monitor unavailable')
    if memory['commit_limit']-baseline_limit>max_growth:
        raise RuntimeError('Job-level commit limit expanded; automatic restart withheld')
    return memory['physical_available']>=MEMORY_RESERVE and memory['commit_available']>=MEMORY_RESERVE


def classify_result(result,summary):
    if not result.get('all_workers_stopped') or not result.get('ports_closed') or result.get('cleanup_errors'):
        return 'halt_cleanup'
    if not result.get('source_unchanged') or not all(result['source_unchanged'].values()):return 'halt_integrity'
    if summary.get('checkpoint_error'):return 'halt_checkpoint'
    if summary.get('error'):return 'halt_error'
    watchdog=result.get('watchdog_failures',[])
    if watchdog:
        wrapped=result.get('error') in (None,'RuntimeError: Parallel training did not finish its decision budget')
        if (wrapped and summary.get('status') in ('interrupted','stopped') and
                all(any(text in reason for text in RESOURCE_REASONS) for reason in watchdog)):
            return 'wait_resources'
        return 'halt_error'
    reason=summary.get('resource_stop_reason') or result.get('error') or ''
    if any(text in reason for text in RESOURCE_REASONS):return 'wait_resources'
    if result.get('status')=='complete':return 'finished'
    return 'halt_error'


def checkpoint_valid(path):
    if not path.is_file():return False
    try:
        with zipfile.ZipFile(path) as archive:return archive.testzip() is None
    except (OSError,zipfile.BadZipFile):return False


def write_status(output,state):
    path=output/'status.json.tmp';path.write_text(json.dumps(state,indent=2)+'\n');path.replace(output/'status.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=50);parser.add_argument('--max-attempts',type=int,default=4)
    parser.add_argument('--max-seconds',type=int,default=43200)
    parser.add_argument('--baseline-commit-limit',type=int,
        help='Optional baseline for the same active job; omit for an explicitly requested new restart');a=parser.parse_args()
    output=a.output.resolve();checkpoint=a.checkpoint.resolve()
    if output.exists() or not output.is_relative_to((ROOT/'derived/verification').resolve()):parser.error('Use a new verification directory')
    if not 1<=a.episodes<=500 or not 1<=a.max_attempts<=8 or not 120<=a.max_seconds<=86400:parser.error('Invalid bounded job budget')
    if not checkpoint_valid(checkpoint):parser.error('Checkpoint ZIP CRC failed or source unavailable')
    memory=windows_memory()
    if memory is None:parser.error('Windows memory monitoring required')
    if a.baseline_commit_limit is not None and not 0<a.baseline_commit_limit<=memory['commit_limit']:
        parser.error('Original commit baseline must be positive and no greater than the current limit')
    baseline=a.baseline_commit_limit or memory['commit_limit'];growth=.125*GIB
    output.mkdir(parents=True);job_stop=output/'STOP_REQUESTED';global_stop=ROOT/'STOP_PARALLEL_TRAINING'
    state=dict(status='waiting_headroom',requested_episodes=a.episodes,completed_episodes=0,successes=0,
        checkpoint=str(checkpoint),source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        attempts=[],supervisor_pid=os.getpid(),baseline_commit_limit=baseline,job_commit_growth_cap=growth,
        baseline_scope='explicit_restart' if a.baseline_commit_limit is None else 'continued_job',
        required_physical_bytes=MEMORY_RESERVE,required_commit_bytes=MEMORY_RESERVE,stable_seconds=60,
        application_changes=False,cache_purges=False,guards_unchanged=True,stop_file=str(job_stop))
    rows=[];started=time.monotonic();stable_since=None;child=None
    environ=dict(os.environ,PCSX_RL_CPU_ONLY='1')
    headroom=float(environ.get('PCSX_RL_COMMIT_HEADROOM_MIB','2048'))
    configured_growth=float(environ.get('PCSX_RL_COMMIT_GROWTH_GIB','.125'))
    if not all(math.isfinite(x) and x>0 for x in (headroom,configured_growth)):raise ValueError('Invalid resource limits')
    environ['PCSX_RL_COMMIT_HEADROOM_MIB']=str(max(2048,headroom))
    environ['PCSX_RL_COMMIT_GROWTH_GIB']=str(min(.125,configured_growth))
    growth=min(growth,configured_growth*GIB)
    state['job_commit_growth_cap']=growth;state['required_commit_bytes']=max(MEMORY_RESERVE,(headroom+4096)*1024**2)
    try:
        while state['completed_episodes']<a.episodes:
            if job_stop.exists() or global_stop.exists():state['status']='stopped_by_user';break
            if time.monotonic()-started>=a.max_seconds:state['status']='wall_budget';break
            memory=windows_memory();ready=headroom_ready(memory,baseline,growth)
            ready=ready and memory['commit_available']>=max(MEMORY_RESERVE,(headroom+4096)*1024**2)
            ready=ready and shutil.disk_usage(output).free>=2*GIB and shutil.disk_usage(ROOT.anchor).free>=5*GIB
            state.update(memory=memory,wall_seconds=time.monotonic()-started)
            if not ready:
                stable_since=None;state['status']='waiting_headroom';write_status(output,state);time.sleep(10);continue
            if stable_since is None:stable_since=time.monotonic()
            if time.monotonic()-stable_since<60:
                state['status']='confirming_stable_headroom';write_status(output,state);time.sleep(10);continue
            if len(state['attempts'])>=a.max_attempts:state['status']='attempt_limit';break
            if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>2*GIB:state['status']='job_storage_limit';break
            run=output/f"attempt_{len(state['attempts'])+1:02d}"
            remaining=a.episodes-state['completed_episodes']
            seconds_left=int(a.max_seconds-(time.monotonic()-started))
            if seconds_left<120:state['status']='wall_budget';break
            command=[sys.executable,str(ROOT/'tools/project.py'),'tools.train_parallel','--checkpoint',str(checkpoint),
                '--output',str(run),'--workers','1','--low-memory','--unified-route','--episodes',str(remaining),
                '--speed','100','--device','cpu','--stop-file',str(job_stop),'--max-seconds',str(min(21600,seconds_left))]
            options=dict(cwd=ROOT,env=environ)
            if os.name=='nt':
                startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
                options.update(creationflags=subprocess.CREATE_NO_WINDOW,startupinfo=startup)
            attempt=dict(output=str(run),source_checkpoint=str(checkpoint))
            state['attempts'].append(attempt)
            with (output/f'{run.name}.log').open('wb') as log:
                child=subprocess.Popen(command,stdout=log,stderr=log,**options)
                state.update(status='training',child_pid=child.pid,current_attempt_progress=None);write_status(output,state)
                while child.poll() is None:
                    if global_stop.exists() or time.monotonic()-started>=a.max_seconds:job_stop.touch(exist_ok=True)
                    current=windows_memory()
                    if current and current['commit_limit']-baseline>growth:job_stop.touch(exist_ok=True)
                    progress=run/'training/curriculum_progress.json'
                    if progress.exists():state['current_attempt_progress']=json.loads(progress.read_text())
                    state['memory']=current;write_status(output,state);time.sleep(5)
            result_path=run/'result.json'
            if not result_path.exists():state['status']='halt_missing_result';break
            result=json.loads(result_path.read_text());summary=result.get('training_result',{})
            summary_path=run/'training/summary.json'
            if not summary and summary_path.exists():summary=json.loads(summary_path.read_text())
            disposition=classify_result(result,summary);new_rows=summary.get('episodes',[]);rows.extend(new_rows)
            state.update(completed_episodes=len(rows),successes=sum(bool(r.get('task_success')) for r in rows))
            attempt.update(exit_code=child.returncode,disposition=disposition,episodes=len(new_rows),updates=summary.get('updates_this_run',0),
                reason=summary.get('resource_stop_reason') or result.get('watchdog_failures') or result.get('error'))
            candidate=run/'training/last.pt'
            if (summary.get('steps_this_run',0) or summary.get('updates_this_run',0)) and not checkpoint_valid(candidate):
                state['status']='halt_checkpoint';break
            if not summary.get('checkpoint_error') and checkpoint_valid(candidate) and disposition not in ('halt_cleanup','halt_integrity'):
                checkpoint=candidate;state['checkpoint']=str(checkpoint)
                state['checkpoint_sha256']=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if disposition.startswith('halt_'):state['status']=disposition;break
            progress=episode_progress(rows,a.episodes,final_stage=True)
            if progress['stop_reason']:
                state['status']='complete' if len(rows)>=a.episodes else 'plateau_stopped';break
            if disposition=='finished':state['status']='plateau_stopped';break
            stable_since=None;state['status']='waiting_headroom';write_status(output,state)
    except KeyboardInterrupt:
        job_stop.touch(exist_ok=True);state['status']='stopped_by_user'
    except Exception as exc:
        state.update(status='halt_error',error=f'{type(exc).__name__}: {exc}')
    finally:
        if child and child.poll() is None:
            job_stop.touch(exist_ok=True)
            try:child.wait(timeout=60)
            except subprocess.TimeoutExpired:state['status']='halt_cleanup_attention'
        state.update(wall_seconds=time.monotonic()-started,supervisor_finished=True)
        write_status(output,state);print(json.dumps(state))


if __name__=='__main__':main()
