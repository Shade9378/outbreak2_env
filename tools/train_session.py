import argparse
import math
import os
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from src.environment.pcsx2_backend import PineClient,verify_state_hash
from tools.storage_guard import StorageGuard


def configure_speed(manifest,speed):
    if not math.isfinite(speed) or not 0<=speed<=100:raise ValueError('Speed must be0..100;0 or >10 requests uncapped')
    from tools.prepare_training_instance import read_ini
    path=Path(manifest['application_data_path'])/'inis/PCSX2.ini'
    config=json.loads(Path(manifest['environment_config']).read_text())
    validate_instance_config(manifest,config)
    ini=read_ini(path);ini['Framerate']['NominalScalar']=str(speed if 0<speed<=10 else 1)
    with path.open('w',encoding='utf-8') as stream:ini.write(stream)
    return speed==0 or speed>10


def validate_instance_config(manifest,config):
    application=Path(manifest.get('application_data_path',Path(manifest['data_path'])/'PCSX2')).resolve()
    if config.get('port')!=manifest['port']:raise ValueError('Private config port differs from owned instance')
    guard=config.get('input_guard') or {}
    settings=Path(guard.get('settings_file','')).resolve()
    if settings!=(application/'inis/PCSX2.ini').resolve():raise ValueError('Private input guard must use owned settings')
    state=Path(config['reset']['state_file']).resolve()
    if not state.is_relative_to((application/'sstates').resolve()):raise ValueError('Reset save must be inside owned private sstates')
    verify_state_hash(config['reset'])


def mute_private_audio(manifest):
    from tools.prepare_training_instance import read_ini
    config=json.loads(Path(manifest['environment_config']).read_text())
    validate_instance_config(manifest,config)
    path=Path(manifest.get('application_data_path',Path(manifest['data_path'])/'PCSX2'))/'inis/PCSX2.ini'
    ini=read_ini(path)
    if not ini.has_section('SPU2/Output'):ini.add_section('SPU2/Output')
    for key,value in (('OutputMuted','true'),('StandardVolume','0'),('FastForwardVolume','0')):ini['SPU2/Output'][key]=value
    with path.open('w',encoding='utf-8') as stream:ini.write(stream)
    return dict(section='SPU2/Output',OutputMuted=True,StandardVolume=0,FastForwardVolume=0,settings=str(path))


def start_instance(manifest,visible=False,timeout=60,unlimited=False):
    port=manifest['port']
    with socket.socket() as probe:
        probe.settimeout(.2)
        if probe.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Training PINE port is already in use; existing process left untouched')
    config=json.loads(Path(manifest['environment_config']).read_text())
    validate_instance_config(manifest,config)
    mute_private_audio(manifest)
    command=[manifest['executable'],'-datapath',manifest['data_path'],'-batch','-nofullscreen']
    config['reset']['verify_clock_reload']=True
    if not visible:command.append('-nogui')
    if unlimited:command.append('-unlimited')
    command.extend(['--',manifest['iso']])
    options={}
    if sys.platform=='win32':
        options['creationflags']=subprocess.CREATE_NO_WINDOW
        if not visible:
            startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
            options['startupinfo']=startup
    log=open(Path(manifest['data_path'])/'launcher.log','ab')
    if config.get('input_backend')=='local_shared':
        options['env']=dict(os.environ,PCSX_RL_LOCAL_PAD=config['local_pad']['name'])
    process=subprocess.Popen(command,stdout=log,stderr=log,**options);log.close()
    deadline=time.monotonic()+timeout
    try:
        while time.monotonic()<deadline:
            if process.poll() is not None:raise RuntimeError('Owned training emulator exited during startup; inspect launcher.log')
            client=None
            try:
                client=PineClient(port,timeout=.5)
                if client.game_id()=='SLUS-20984':
                    if config.get('input_backend')=='local_shared':
                        import psutil
                        config['local_pad']['consumer_pid']=process.pid
                        config['owned_process']=dict(pid=process.pid,created=psutil.Process(process.pid).create_time(),executable=manifest['executable'])
                    Path(manifest['environment_config']).write_text(json.dumps(config,indent=2)+'\n')
                    return process
            except (OSError,RuntimeError):pass
            finally:
                if client:client.close()
            time.sleep(.2)
        raise TimeoutError('Isolated emulator PINE startup timed out')
    except BaseException:
        stop_instance(process);raise


def stop_instance(process):
    if process.poll() is None:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)


def validate_controls(manifest):
    import numpy as np
    from src.environment.telemetry_backend import TelemetryBackend
    from src.environment.outbreak_env import OutbreakEnv
    path=Path(manifest['environment_config']);config=json.loads(path.read_text())
    backend=TelemetryBackend(config);env=OutbreakEnv(backend,**dict(config['env'],reward_mode='zero'))
    try:
        env.reset();before=backend.client.read(backend.fields)
        env.updates_per_action=12
        env.step(np.array([3,0,0,0,0,0,0,0,0],dtype=np.int64))
        after=backend.client.read(backend.fields)
        delta=(after['heading']-before['heading']+32768)%65536-32768
        if not 7000<=delta<=17000:raise RuntimeError(f'Private controller turn did not validate: {delta}')
        env.reset()
        evidence=dict(owned_index=backend.controller.user_index,heading_before=before['heading'],
                      heading_after=after['heading'],heading_delta=delta,private_mapping_guard=True)
    finally:env.close()
    config['controls_verified']=True;path.write_text(json.dumps(config,indent=2)+'\n')
    manifest['controls_validated']=True;manifest['control_evidence']=evidence
    (Path(manifest['data_path'])/'instance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return evidence


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--instance',type=Path,default=Path('derived/training/emulator/instance.json'))
    p.add_argument('--validate-controls',action='store_true');p.add_argument('--visible',action='store_true')
    p.add_argument('--steps',type=int,default=500000);p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--action-set',choices=['raw','semantic'],default='semantic')
    p.add_argument('--observation-mode',choices=['state','visual','hybrid'],default='state')
    p.add_argument('--rollout-steps',type=int,default=128);p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--max-seconds',type=float,default=172800);p.add_argument('--resume',type=Path)
    p.add_argument('--zero-reward-smoke',action='store_true')
    p.add_argument('--reward-mode',choices=['game_score','outcome'])
    p.add_argument('--legacy-raw-buttons',action='store_true')
    p.add_argument('--allow-raw-pause',action='store_true')
    p.add_argument('--full-step-logging',action='store_true')
    p.add_argument('--checkpoint-seconds',type=float,default=300)
    p.add_argument('--checkpoint-updates',type=int,default=8)
    p.add_argument('--checkpoint-keep',type=int,default=3)
    p.add_argument('--speed',type=float,default=1,help='0 or >10 requests uncapped; actual speed is hardware limited')
    p.add_argument('--encoder',choices=['legacy','map_state_v1'],default='map_state_v1')
    p.add_argument('--asynchronous',action='store_true')
    p.add_argument('--discount-mode',choices=['decision','game_time'],default='game_time')
    p.add_argument('--objective-potential',type=float,default=0.)
    p.add_argument('--verified-objectives',type=Path)
    p.add_argument('--navigation-task',type=Path)
    p.add_argument('--navigation-reward',choices=['potential_v1','distance_cost_v1'])
    p.add_argument('--learning-rate',type=float,default=2.5e-4)
    p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--gae-lambda',type=float,default=.95)
    p.add_argument('--entropy-coefficient',type=float,default=.01)
    p.add_argument('--target-kl',type=float,default=.03)
    p.add_argument('--disable-target-kl',action='store_true')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--no-anneal-lr',action='store_true')
    p.add_argument('--pose-only',action='store_true')
    restricted=p.add_mutually_exclusive_group()
    restricted.add_argument('--movement-only',action='store_true')
    restricted.add_argument('--navigation-door-only',action='store_true')
    a=p.parse_args();manifest=json.loads(a.instance.read_text())
    if a.navigation_task and not a.navigation_reward:p.error('Navigation tasks require an explicit --navigation-reward selection')
    if a.navigation_reward and not a.navigation_task:p.error('--navigation-reward requires --navigation-task')
    if a.checkpoint_updates<0 or not 1<=a.checkpoint_keep<=10:p.error('Checkpoint interval must be nonnegative and keep must be1..10')
    if not a.disable_target_kl and (not math.isfinite(a.target_kl) or a.target_kl<=0):p.error('Target KL must be positive')
    if not a.validate_controls and not a.output:p.error('--output required for training')
    if not a.validate_controls and not manifest.get('controls_validated'):p.error('Run --validate-controls before training')
    if not a.validate_controls:StorageGuard(a.output).check(force=True)
    unlimited=configure_speed(manifest,a.speed)
    process=start_instance(manifest,a.visible or a.observation_mode!='state',unlimited=unlimited)
    try:
        if a.validate_controls:print(json.dumps(validate_controls(manifest),indent=2));return
        command=[sys.executable,str(Path(__file__).with_name('project.py')),'tools.train_online','--live',
            '--config',manifest['environment_config'],'--output',str(a.output),'--steps',str(a.steps),
            '--device',a.device,'--action-set',a.action_set,'--observation-mode',a.observation_mode,'--max-seconds',str(a.max_seconds),
            '--rollout-steps',str(a.rollout_steps),'--epochs',str(a.epochs)]
        command.extend(['--checkpoint-seconds',str(a.checkpoint_seconds)])
        command.extend(['--checkpoint-updates',str(a.checkpoint_updates),'--checkpoint-keep',str(a.checkpoint_keep)])
        command.extend(['--learning-rate',str(a.learning_rate),'--gamma',str(a.gamma),'--gae-lambda',str(a.gae_lambda),
            '--entropy-coefficient',str(a.entropy_coefficient),'--seed',str(a.seed),'--target-kl',str(a.target_kl)])
        if a.disable_target_kl:command.append('--disable-target-kl')
        if a.no_anneal_lr:command.append('--no-anneal-lr')
        if a.pose_only:command.append('--pose-only')
        if a.movement_only:command.append('--movement-only')
        if a.navigation_door_only:command.append('--navigation-door-only')
        if a.full_step_logging:command.append('--full-step-logging')
        if a.observation_mode!='state':
            from tools.debug_recording import WindowsCapture
            capture=WindowsCapture();deadline=time.monotonic()+10;windows=[]
            while time.monotonic()<deadline:
                windows=[w for w in capture.windows() if w['pid']==process.pid]
                if windows:break
                time.sleep(.1)
            if not windows:raise RuntimeError('Owned emulator render window is not available for visual input')
            window=max(windows,key=lambda w:w['region']['width']*w['region']['height'])
            command.extend(['--game-window',str(window['hwnd'])])
        if a.resume:command.extend(['--resume',str(a.resume)])
        command.extend(['--encoder',a.encoder,'--discount-mode',a.discount_mode,'--objective-potential',str(a.objective_potential)])
        if a.asynchronous:command.append('--asynchronous')
        if a.navigation_task:command.extend(['--navigation-task',str(a.navigation_task)])
        if a.navigation_reward:command.extend(['--navigation-reward',a.navigation_reward])
        if a.verified_objectives:command.extend(['--verified-objectives',str(a.verified_objectives)])
        if a.reward_mode:command.extend(['--reward-mode',a.reward_mode])
        if a.action_set=='raw' and not a.legacy_raw_buttons:command.append('--raw-menu-buttons')
        if a.action_set=='raw' and not a.legacy_raw_buttons and not a.allow_raw_pause:command.append('--exclude-raw-pause')
        if a.zero_reward_smoke:command.append('--zero-reward-smoke')
        result=subprocess.run(command)
        if result.returncode:raise SystemExit(result.returncode)
    finally:stop_instance(process)


if __name__=='__main__':main()
