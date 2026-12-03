"""Record bounded frozen-policy trials in an isolated visible game window."""
import argparse
import copy
import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from tools.benchmark_parallel_sampler import Worker,clone_instance,PROJECT,digest
from tools.cleanrl_env import make_factory
from tools.debug_recording import Recording,WindowsCapture
from tools.frozen_pickup_prefix import policy_digest
from tools.route_consolidation import load_route_policy,probabilities
from tools.storage_guard import StorageGuard,windows_memory,GIB
from tools.train_session import start_instance,configure_speed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trials',type=int,default=3)
    parser.add_argument('--speed',type=float,default=100)
    parser.add_argument('--seed',type=int,default=300000)
    parser.add_argument('--low-memory',action='store_true')
    a=parser.parse_args();output=a.output.resolve();checkpoint=a.checkpoint.resolve()
    if output.exists() or not output.is_relative_to((PROJECT/'derived/verification').resolve()):parser.error('Use a new verification directory')
    if not 1<=a.trials<=3:parser.error('Use one to three trials')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    guard=StorageGuard(output);guard.check(force=True)
    if windows_memory()['physical_available']<2.75*GIB:raise RuntimeError('Prelaunch RAM reserve: 2.75 GiB')
    policy,saved=load_route_policy(checkpoint);initial=policy_digest(policy)
    config=copy.deepcopy(saved['configuration']['environment'])
    if config.get('learning_objective',{}).get('task',{}).get('success_mode')!='zoo_entry':raise ValueError('Zoo-entry checkpoint required')
    output.mkdir(parents=True)
    template=json.loads((PROJECT/'derived/training/emulator/instance.json').read_text())
    protected=[checkpoint,Path(template['source_save']),Path(template['source_settings'])]
    protected.extend(Path(p) for p in template.get('source_card_hashes',{}))
    hashes={str(p):digest(p) for p in protected}
    worker=Worker(clone_instance(template,config,output/'worker_0',0))
    began=time.monotonic();recorder=None;generator=torch.Generator().manual_seed(a.seed)
    report=dict(status='starting',training=False,checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
        seed=a.seed,sampling='sampled',requested_speed=a.speed,video_clock='host wall time, 20 fps',
        one_actor=True,policy_switching=False,manual_gameplay=False,audio=False,trials=[],
        setup='Save 3; enemies and ordinary pickups removed; Joseph notebook retained; privileged state and target-bearing policy')
    def persist():(output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    def check():
        guard.check()
        if windows_memory()['physical_available']<1.5*GIB:raise RuntimeError('Physical RAM reserve: 1.5 GiB')
        if (PROJECT/'STOP_PARALLEL_TRAINING').exists() or (output/'STOP_REQUESTED').exists():raise KeyboardInterrupt()
        if time.monotonic()-began>1800:raise TimeoutError('Recording job exceeded 30-minute bound')
        if sum(p.stat().st_size for p in output.rglob('*.mp4'))>GIB:raise RuntimeError('Video storage limit: 1 GiB')
    try:
        check();worker.process=start_instance(worker.manifest,visible=True,unlimited=configure_speed(worker.manifest,a.speed))
        cfg=json.loads(Path(worker.manifest['environment_config']).read_text())
        worker.env=make_factory(cfg,action_set='semantic',encoder='legacy',stop_requested=lambda:(output/'STOP_REQUESTED').exists())()
        worker.env.reset();capture=WindowsCapture();window=None
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            check();windows=[w for w in capture.windows() if w['pid']==worker.process.pid]
            if windows:window=max(windows,key=lambda w:w['region']['width']*w['region']['height']);break
            time.sleep(.2)
        if window is None:raise RuntimeError('Owned render window unavailable')
        (output/'ready.json').write_text(json.dumps(window,indent=2)+'\n',encoding='utf-8')
        report.update(status='awaiting_window_activation',window=window);persist()
        deadline=time.monotonic()+180
        while not (output/'START_RECORDING').exists():
            check()
            if time.monotonic()>deadline:raise TimeoutError('Recording start not requested within three minutes')
            time.sleep(.2)
        if capture.foreground()!=window['hwnd']:raise RuntimeError('Owned game window must be foreground for recording')
        horizon=config['learning_objective']['task']['horizon']
        for trial in range(1,a.trials+1):
            check();obs,info=worker.env.reset()
            recorder=Recording(output/f'trial_{trial:02d}',20,window,dict(source='frozen PPO policy'),
                dict(checkpoint_sha256=report['checkpoint_sha256'],requested_speed=a.speed,seed=a.seed,trial=trial,setup=report['setup']))
            recorder.start_video(capture);report['status']='recording';persist()
            total_reward=0.;started=time.monotonic();last_progress=started
            for decision in range(1,horizon+1):
                check()
                if recorder.error:raise RuntimeError(recorder.error)
                if capture.foreground()!=window['hwnd']:raise RuntimeError('Render window lost foreground; recording halted')
                action=int(torch.multinomial(probabilities(policy,obs),1,generator=generator).item())
                recorder.inputs.write(dict(kind='policy_action',**recorder.clock.stamp(),decision=decision,action=action))
                before=time.perf_counter_ns();obs,reward,term,trunc,info=worker.env.step(np.int64(action));after=time.perf_counter_ns()
                total_reward+=float(reward)
                recorder.state(dict(observation=obs.tolist(),room=info['diagnostics'].get('room'),
                    milestones=info.get('notebook_task',{}).get('milestones',[])),[],before,after)
                if time.monotonic()-last_progress>5:
                    (output/'progress.json').write_text(json.dumps(dict(trial=trial,decision=decision,room=info['diagnostics'].get('room'),
                        milestones=info.get('notebook_task',{}).get('milestones',[]),seconds=time.monotonic()-started))+'\n')
                    last_progress=time.monotonic()
                if term or trunc:break
            else:raise RuntimeError('Trial exceeded configured episode horizon')
            time.sleep(1);recorder.close()
            if recorder.error:raise RuntimeError(recorder.error)
            row=dict(trial=trial,decisions=decision,task_success=bool(info.get('task_success')),return_=total_reward,
                room=info['diagnostics'].get('room'),milestones=info.get('notebook_task',{}).get('milestones',[]),
                wall_seconds=time.monotonic()-started,video=str(recorder.folder/'pcsx2.mp4'),frames=recorder.frame_count)
            report['trials'].append(row);recorder=None;persist()
            if row['task_success']:
                shutil.copy2(row['video'],output/'success.mp4');report.update(status='success',video=str(output/'success.mp4'));break
        else:report['status']='no_success_in_bounded_trials'
    except KeyboardInterrupt:report['status']='stopped'
    except Exception as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        if recorder:
            try:recorder.close()
            except Exception as exc:report['recording_cleanup_error']=str(exc)
        try:worker.close()
        except Exception as exc:report['worker_cleanup_error']=str(exc)
        report.update(wall_seconds=time.monotonic()-began,policy_unchanged=policy_digest(policy)==initial,
            source_unchanged={p:digest(p)==value for p,value in hashes.items()},
            worker_stopped=worker.process is None or worker.process.poll() is not None,resources=guard.report())
        persist();print(json.dumps({k:report.get(k) for k in ('status','video','error','worker_stopped')}),flush=True)


if __name__=='__main__':main()
