"""Measure emulator and environment throughput without policy training."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from tools.bounded_log import navigation_pose
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard,ResourceLimitError
from tools.train_session import configure_speed,start_instance,stop_instance


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--speeds',type=float,nargs='+',default=[1,50,100])
    parser.add_argument('--routes',action='store_true')
    parser.add_argument('--isolated-pulses',action='store_true')
    parser.add_argument('--isolated-repeats',type=int,default=2)
    args=parser.parse_args()
    if not 1<=args.isolated_repeats<=20:parser.error('Isolated repeats must be 1..20')
    args.output.mkdir(parents=True,exist_ok=False)
    guard=StorageGuard(args.output);guard.check(force=True)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    settings=Path(manifest['application_data_path'])/'inis/PCSX2.ini';settings_before=settings.read_bytes()
    hashes={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_save','source_settings')}
    stop_file=Path('STOP_SPEED_BENCHMARK')
    saved=torch.load('derived/training/restaurant_entry_20261128/training/last.pt',map_location='cpu',weights_only=True)
    report=dict(training=False,status='running',profiles=[],routes=[],stop_file=str(stop_file),
        request_semantics='50 and 100 both select uncapped; actual acceleration is measured, not assumed')
    try:
        for speed in args.speeds:
            if stop_file.exists():raise KeyboardInterrupt()
            process=env=None;case=dict(requested_speed=speed)
            report['profiles'].append(case)
            try:
                uncapped=configure_speed(manifest,speed);case['effective_mode']='uncapped' if uncapped else 'limited'
                process=start_instance(manifest,visible=False,unlimited=uncapped)
                config=json.loads(Path(manifest['environment_config']).read_text())
                for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback','navigation_setup'):
                    config[key]=copy.deepcopy(saved['configuration']['environment'][key])
                config['notebook_gate']=True;config['env']['reward_mode']='zero'
                config['learning_objective']=dict(gamma=.995,reward_scale=100,
                    task=json.loads(Path('data/tasks/notebook_gate.json').read_text()))
                env=make_factory(config,action_set='semantic',stop_requested=stop_file.exists)()
                backend=env.unwrapped.backend;resets=[];rates=[]
                for trial in range(3):
                    started=time.monotonic();obs,info=env.reset()
                    resets.append(dict(wall_seconds=time.monotonic()-started,proof=info['diagnostics'].get('reset_reload'),
                        health=info['diagnostics']['player_health']))
                    env.clock.resume()
                    try:
                        backend.release();first=backend.read();began=time.monotonic()
                        while time.monotonic()-began<2:
                            guard.check()
                            if stop_file.exists():raise KeyboardInterrupt()
                            time.sleep(.05);last=backend.read()
                            if last.diagnostics['player_health']!=2000:raise RuntimeError('Free-running health guard')
                        wall=time.monotonic()-began
                        rates.append(dict(wall_seconds=wall,game_counter_delta=last.tick-first.tick,
                            simulated_seconds_per_wall_second=(last.tick-first.tick)/30/wall))
                    finally:env.clock.freeze()
                obs,info=env.reset();initial_tick=info['game_counter'];steps=[];began=time.monotonic()
                for index,action in enumerate([0,2,3,1]*16):
                    guard.check();before=navigation_pose(obs,env.interface)
                    obs,_,term,trunc,info=env.step(np.int64(action));after=navigation_pose(obs,env.interface)
                    if term or trunc or info['diagnostics']['player_health']!=2000:raise RuntimeError('Step health/outcome/timing guard')
                    delta=(math.atan2(after[3],after[4])-math.atan2(before[3],before[4])+math.pi)%(2*math.pi)-math.pi
                    phases=info.get('semantic_phases',[])
                    steps.append(dict(index=index,action=action,heading_delta_radians=delta,
                        moved_world_units=float(np.linalg.norm(np.array(after[:3])-before[:3])*1000),
                        elapsed_updates=info['total_elapsed_updates'],phases=phases))
                wall=time.monotonic()-began
                holds=[phase.get('input_hold_updates',0)-phase['updates'] for step in steps for phase in step['phases']]
                turns=[step for step in steps if step['action'] in (2,3)]
                turn_ok=sum((step['heading_delta_radians']>0 if step['action']==2 else step['heading_delta_radians']<0) for step in turns)
                case.update(status='complete',resets=resets,free_running=rates,steps=steps,
                    closed_loop=dict(decisions=len(steps),wall_seconds=wall,decisions_per_second=len(steps)/wall,
                        simulated_seconds_per_wall_second=(info['game_counter']-initial_tick)/30/wall,
                        correct_turn_direction=turn_ok,turn_attempts=len(turns),
                        forward_moves=sum(step['moved_world_units']>.5 for step in steps if step['action']==1),
                        hold_overshoot_p95=float(np.percentile(holds,95)),hold_overshoot_max=float(max(holds))))
                if args.isolated_pulses:
                    obs,info=env.reset();case['isolated_pulses']=[]
                    for action in (2,3,1)*args.isolated_repeats:
                        for _ in range(4):obs,_,_,_,_=env.step(np.int64(0))
                        before=navigation_pose(obs,env.interface)
                        obs,_,_,_,pulse_info=env.step(np.int64(action));immediate=navigation_pose(obs,env.interface)
                        for _ in range(4):obs,_,_,_,_=env.step(np.int64(0))
                        settled=navigation_pose(obs,env.interface)
                        def angle(pose):return math.atan2(pose[3],pose[4])
                        def rotation(pose):return (angle(pose)-angle(before)+math.pi)%(2*math.pi)-math.pi
                        case['isolated_pulses'].append(dict(action=action,immediate_radians=rotation(immediate),
                            settled_radians=rotation(settled),immediate_distance=float(np.linalg.norm(np.array(immediate[:3])-before[:3])*1000),
                            settled_distance=float(np.linalg.norm(np.array(settled[:3])-before[:3])*1000),
                            phases=pulse_info.get('semantic_phases',[])))
                print(json.dumps(dict(requested_speed=speed,free_x=float(np.median([r['simulated_seconds_per_wall_second'] for r in rates])),
                    closed_loop=case['closed_loop'])),flush=True)
            except ResourceLimitError:raise
            except Exception as exc:
                case.update(status='failed',error=f'{type(exc).__name__}: {exc}');print(json.dumps(case),flush=True)
            finally:
                try:
                    if env:env.close()
                finally:
                    if process:stop_instance(process);case['private_process_stopped']=process.poll() is not None
                (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        if args.routes:
            for speed in args.speeds:
                guard.check(force=True)
                if stop_file.exists():raise KeyboardInterrupt()
                target=args.output/f'route_{speed:g}x';started=time.monotonic()
                with (args.output/f'route_{speed:g}x.log').open('w') as stream:
                    child=subprocess.Popen([sys.executable,'tools/project.py','tools.probe_notebook_gate_flow',
                        '--flow','--speed',str(speed),'--stop-file',str(stop_file),'--output',str(target)],
                        stdout=stream,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
                    try:
                        while child.poll() is None:
                            guard.check();time.sleep(.2)
                    finally:
                        if child.poll() is None:
                            stop_file.write_text('Benchmark parent requested bounded stop\n')
                            for _ in range(150):
                                if child.poll() is not None:break
                                time.sleep(.2)
                            if child.poll() is None:
                                import psutil
                                owned=json.loads(Path(manifest['environment_config']).read_text())['owned_process']
                                private=psutil.Process(owned['pid'])
                                if private.create_time()!=owned['created'] or Path(private.exe()).resolve()!=Path(manifest['executable']).resolve():
                                    raise RuntimeError('Private process identity changed during cleanup')
                                private.terminate();child.terminate();child.wait(timeout=10)
                    outcome=json.loads((target/'result.json').read_text())
                    report['routes'].append(dict(outcome,requested_speed=speed,wall_seconds=time.monotonic()-started,
                        exit_code=child.returncode))
                    print(json.dumps(report['routes'][-1]),flush=True)
        report['status']='complete'
    except BaseException as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        settings.write_bytes(settings_before)
        report['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==digest for key,digest in hashes.items()}
        report['private_settings_restored']=settings.read_bytes()==settings_before
        report['training_stop_marker_preserved']=Path('STOP_POLICY').exists()
        report['resources']=guard.report()
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
