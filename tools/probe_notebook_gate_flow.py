"""Bounded private-instance diagnostic, excluded from policy training data."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile
import numpy as np
import torch
from src.environment.pcsx2_backend import Field
from tools.bounded_log import navigation_pose
from tools.cleanrl_env import make_factory,private_wall_time_scale
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fresh-gate',action='store_true');p.add_argument('--diagnostic-slot',type=int);p.add_argument('--flow',action='store_true');p.add_argument('--gate-session',action='store_true')
    p.add_argument('--speed',type=float,default=1);p.add_argument('--stop-file',type=Path,default=Path('STOP_POLICY'))
    p.add_argument('--step-timeout',type=float)
    p.add_argument('--native-boundary',action='store_true')
    p.add_argument('--lean-sampler',action='store_true');p.add_argument('--native-batch',action='store_true')
    goals=p.add_mutually_exclusive_group();goals.add_argument('--pickup-only',action='store_true');goals.add_argument('--enter-zoo',action='store_true');goals.add_argument('--exit-only',action='store_true')
    a=p.parse_args()
    if a.step_timeout is not None and not 1<=a.step_timeout<=30:p.error('Diagnostic step timeout must be 1..30 seconds')
    if a.native_boundary and (a.diagnostic_slot is not None or a.gate_session or a.fresh_gate or not (a.flow or a.pickup_only or a.exit_only or a.enter_zoo)):
        p.error('Native boundary diagnostic supports automatic flows only')
    a.output.mkdir(parents=True,exist_ok=False);guard=StorageGuard(a.output);guard.check(force=True)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    settings=Path(manifest['application_data_path'])/'inis/PCSX2.ini';settings_before=settings.read_bytes()
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_save','source_settings')}
    process=env=None;report=dict(status='running',training=False,requested_speed=a.speed,effective_mode='uncapped' if a.speed==0 or a.speed>10 else 'limited',
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());started=time.monotonic();seq=0
    report['implementation_hashes']={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
        'src/environment/semantic_actions.py','src/environment/outbreak_env.py','src/environment/document_pickups.py',
        'src/environment/navigation_prompt_actions.py','tools/native/local_xinput.c')}
    try:
        process=start_instance(manifest,visible=False,unlimited=configure_speed(manifest,a.speed))
        config=json.loads(Path(manifest['environment_config']).read_text())
        saved=torch.load('derived/training/restaurant_entry_20261128/training/last.pt',map_location='cpu',weights_only=True)
        for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback','navigation_setup'):
            config[key]=copy.deepcopy(saved['configuration']['environment'][key])
        config.pop('learning_objective',None)
        if a.native_boundary:config['input_boundary']='native_poll_gate_v1'
        if a.lean_sampler:config['lean_navigation']=True
        if a.native_batch:config['native_batch']=True
        if a.step_timeout is not None:
            config.setdefault('env',{})['step_timeout']=a.step_timeout/private_wall_time_scale(config);report['diagnostic_step_timeout']=a.step_timeout
        if a.flow or a.pickup_only or a.exit_only or a.enter_zoo:
            config['notebook_gate']=True
            task='notebook_pickup' if a.pickup_only else 'notebook_restaurant_exit' if a.exit_only else 'notebook_zoo_entry' if a.enter_zoo else 'notebook_gate'
            config['learning_objective']=dict(gamma=.995,reward_scale=100,
                task=json.loads(Path('data/tasks',task+'.json').read_text()))
        env=make_factory(config,action_set='semantic',stop_requested=lambda:a.stop_file.exists())();obs,info=env.reset();backend=env.unwrapped.backend
        report['effective_wall_budgets']={key:getattr(env.unwrapped,key) for key in ('step_timeout','transition_timeout','result_timeout')}
        def active(fn):
            if a.native_boundary:return fn()
            env.clock.resume()
            try:return fn()
            finally:env.clock.freeze()
        if a.diagnostic_slot is not None:
            if not 80<=a.diagnostic_slot<=89:raise ValueError('Only owned diagnostic slots 80..89')
            from src.environment.reset_protocol import load_verified
            state_path=Path(manifest['application_data_path'])/'sstates'/f'SLUS-20984 (1E65A50E).{a.diagnostic_slot:02d}.p2s'
            digest=hashlib.sha256(state_path.read_bytes()).hexdigest()
            class DiagnosticClient:
                def read(self,fields):return backend.client.read(fields)
                def load_slot(self,slot):
                    backend.identity()
                    if slot!=a.diagnostic_slot or hashlib.sha256(state_path.read_bytes()).hexdigest()!=digest:
                        raise RuntimeError('Diagnostic save identity changed')
                    backend.release()
                    if backend.client._request(bytes([10,slot])):raise RuntimeError('Unexpected diagnostic load reply')
            active(lambda:load_verified(DiagnosticClient(),dict(slot=a.diagnostic_slot,state_file=str(state_path),
                expected=dict(health=dict(value=2000),resource_scenario=dict(value=40),resource_room=dict(value=3))),backend.fields))
            obs,_,_,_,info=active(env.env.synchronize)
            report['diagnostic_slot']=a.diagnostic_slot;report['eligible_training_proof']=False
        def fields():
            values=active(lambda:backend.client.read([Field('files',0x4DA160,'u32'),Field('events',0x3D4EFC,'u32'),
                Field('world_events',0x3D4EF8,'u32'),Field('message_active',0x4DB3CA,'u8'),Field('message_pointer',0x4C5E00,'u32'),
                Field('file_pointer',0x7B6548,'u32'),Field('file_mode',0x7BAA7E,'u8'),
                Field('a',0x4C5E48,'f32'),Field('b',0x4C5E50,'f32'),Field('heading',0x4C5EA2,'i16'),
                Field('ui_kind',0x7B6CA4,'u8'),Field('ui_active',0x4DB3AE,'u8'),Field('ui_submenu',0x7B6CA2,'u8')]+
                [Field(f'manager_{i:02x}',0x7B6C80+i,'u32') for i in range(0,64,4)]))
            pointer=values['file_pointer']
            if 0x10000<=pointer<0x2000000-0x3AC0:
                values.update(active(lambda:backend.client.read([Field(f'file_{i:04x}',pointer+i,'u8') for i in range(0x3A90,0x3AB0)])))
            pointer=values['message_pointer']
            if 0x10000<=pointer<0x2000000-0x80:
                values.update(active(lambda:backend.client.read([Field(f'message_{i:02x}',pointer+i,'u32') for i in range(0,32,4)])))
            return values
        origin=fields();last_term=False
        def record(label):
            row=dict(label=label,fields=fields(),diagnostics=info['diagnostics'],notebook_task=info.get('notebook_task'),
                document_read_exit_verified=info.get('document_read_exit_verified'),document_pages_visited=info.get('document_pages_visited'),game_counter=info.get('game_counter'),input_applied=info.get('input_applied'),phases=info.get('semantic_phases'))
            (a.output/'latest.json').write_text(json.dumps(row,indent=2)+'\n')
            with (a.output/'trace.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            print(json.dumps(dict(label=label,fields=row['fields'],ui=row['diagnostics']['ui'],action=row['diagnostics']['player_action'])),flush=True)
        def step(action):
            nonlocal obs,info,last_term
            guard.check()
            if time.monotonic()-started>1500 or a.stop_file.exists():raise TimeoutError('Diagnostic budget/stop')
            obs,_,term,trunc,info=env.step(np.int64(action))
            last_term=term
            interrupted=[phase for phase in info.get('semantic_phases',[]) if phase.get('input_interrupted')]
            if interrupted:report.setdefault('input_interruptions',[]).append(dict(action=action,game_counter=info.get('game_counter'),phases=interrupted))
            if term and not info.get('task_success') or trunc or info['diagnostics']['player_health']!=2000:
                raise RuntimeError('Diagnostic health/outcome/timing guard')
        def goto(target,tolerance=70):
            for attempt in range(180):
                if a.enter_zoo and info.get('task_success'):return
                pose=navigation_pose(obs,env.interface);point=(origin['a']+1000*pose[0],origin['b']+1000*pose[2])
                dx,dz=target[0]-point[0],target[1]-point[1]
                if math.hypot(dx,dz)<tolerance:return
                error=(math.atan2(dx,dz)-math.atan2(pose[3],pose[4])+math.pi)%(2*math.pi)-math.pi
                step((2 if error>0 else 3) if abs(error)>.26 else 1)
            record('approach_stall');raise RuntimeError('Diagnostic approach stalled')
        if a.diagnostic_slot is not None:record('restored_private_diagnostic')
        elif not a.fresh_gate:
            for target in ((12000,12200),(12000,13400),(12700,14200)):goto(target,80)
            goto((13190,14700),65)
            record('restaurant_approach')
            for _ in range(24):
                step(4)
                if info['diagnostics']['room']==1:break
                step(2)
            if info['diagnostics']['room']!=1:raise RuntimeError('Restaurant not entered')
            goto((14430,14470),55)
            for _ in range(6):
                step(4)
                if fields()['files']&4:break
                step(2)
            if a.pickup_only:
                record('notebook_pickup_terminal')
                report['notebook_pickup_verified']=bool(info.get('task_success') and last_term)
                if not report['notebook_pickup_verified']:raise RuntimeError('Notebook acquisition did not terminate pickup stage')
                report['status']='complete';return
            for _ in range(8):
                if info['diagnostics']['ui'].get('active') is True:break
                step(2);step(4)
            record('notebook_approach')
            if a.flow or a.exit_only or a.enter_zoo:
                step(5);record('read_and_exit')
                if not info.get('document_read_exit_verified'):raise RuntimeError('Read/exit macro not verified')
                report['read_exit_verified']=True
                step(5);record('reopen_read_and_exit')
                if not info.get('document_read_exit_verified'):raise RuntimeError('Document recovery not verified')
                report['recovery_verified']=True
                goto((13270,14700),65)
                record('restaurant_exit_approach')
                for _ in range(24):
                    step(4)
                    if info['diagnostics']['room']==3:break
                    step(2)
                if info['diagnostics']['room']!=3:
                    record('restaurant_exit_failed');raise RuntimeError('Return outside failed')
                record('returned_outside')
                if a.exit_only:
                    report['restaurant_exit_verified']=bool(info.get('task_success') and last_term and info['diagnostics']['room']==3)
                    if not report['restaurant_exit_verified']:raise RuntimeError('Qualified restaurant exit did not terminate')
                    report['status']='complete';return
                for point in ((12000,13400),(12000,12200),(11780,11200)):goto(point,80)
                goto((11720,10880),60)
                record('gate_approach')
                for _ in range(0 if a.gate_session else 16):
                    step(4);record('gate_confirm')
                    if info.get('task_success') or a.enter_zoo and info['diagnostics']['notebook_gate'].get('gate_solved'):break
                    step(2)
                report['gate_verified']=bool(info.get('task_success'))
                if a.enter_zoo:
                    if not info.get('task_success') and info['diagnostics']['notebook_gate'].get('gate_solved'):
                        goto((11350,10490),10)
                        if not info.get('task_success'):step(4)
                    report['zoo_entry_verified']=bool(info.get('task_success') and last_term and info['diagnostics']['room']==4)
                    if not report['zoo_entry_verified']:raise RuntimeError('Gate completion was not followed by actual zoo entry')
                    report['gate_verified']=True;record('entered_zoo_terminal');report['status']='complete';return
                if not a.gate_session:
                    if not report['gate_verified']:raise RuntimeError('Gate prompt sequence not verified')
                    heading_before=fields()['heading']
                    for _ in range(8):step(0)
                    for _ in range(12):step(2)
                    record('gate_control_recovered')
                    report['gate_control_recovered']=fields()['heading']!=heading_before
                    if not report['gate_control_recovered']:raise RuntimeError('Control did not recover after gate completion')
                    report['status']='complete'
                    return
        else:
            goto((11780,11200),80);goto((11720,10880),80);record("fresh_gate_approach")
        command=a.output/'command.json';bad_command_started=None
        while time.monotonic()-started<1500:
            if not command.exists():time.sleep(.1);continue
            try:payload=json.loads(command.read_text())
            except json.JSONDecodeError:
                if bad_command_started is None:bad_command_started=time.monotonic()
                if time.monotonic()-bad_command_started>1:raise
                time.sleep(.02);continue
            bad_command_started=None;command.unlink()
            if payload.get('stop'):
                report['gate_verified']=bool(info.get('task_success'));break
            if payload.get('hold_seconds'):
                env.clock.resume()
                try:time.sleep(min(45,float(payload['hold_seconds'])))
                finally:env.clock.freeze()
            if payload.get('peek'):
                requested=payload['peek']
                if len(requested)>8 or any(not 0x10000<=address<0x2000000-128 for address in requested):raise ValueError('Bounded peek addresses required')
                values=active(lambda:backend.client.read([Field(f'{address+i:08x}',address+i,'u32') for address in requested for i in range(0,64,4)]))
                (a.output/f'peek_{seq}.json').write_text(json.dumps(values,indent=2)+'\n')
            if payload.get('snapshot'):
                directory=Path(manifest['application_data_path'])/'sstates'
                slot=next((i for i in range(80,90) if not (directory/f'SLUS-20984 (1E65A50E).{i:02d}.p2s').exists()),None)
                if slot is None:raise ValueError('Diagnostic snapshot slot budget')
                target=directory/f'SLUS-20984 (1E65A50E).{slot:02d}.p2s'
                if target.exists():raise RuntimeError('Diagnostic snapshot must not overwrite an existing save')
                def save():
                    backend.client._request(bytes([9,slot]));time.sleep(1)
                active(save)
                deadline=time.monotonic()+10
                while not zipfile.is_zipfile(target):
                    if time.monotonic()>deadline:raise TimeoutError('Diagnostic screenshot state was not saved')
                    time.sleep(.1)
                with zipfile.ZipFile(target) as archive:
                    images=[name for name in archive.namelist() if name.lower().endswith('.png')]
                    if len(images)!=1:raise RuntimeError('Expected one state thumbnail')
                    (a.output/f'screen_{seq}.png').write_bytes(archive.read(images[0]))
            if 'goto' in payload:goto(payload['goto'],payload.get('tolerance',70))
            for action in payload.get('actions',[]):step(action);record(f'action_{action}')
            if payload.get('extra'):
                def extra_step():
                    backend.set_extra_buttons(tuple(payload['extra']))
                    raw=env.unwrapped;raw.updates_per_action=6
                    return raw.step(np.zeros(9,np.int64))
                active(extra_step)
                obs,_,_,_,info=active(env.env.synchronize);record('extra')
            for buttons in payload.get('raw',[]):
                env.clock.resume()
                try:
                    raw=env.unwrapped;raw.updates_per_action=6
                    _,_,term,trunc,info=raw.step(np.asarray(buttons,np.int64))
                    backend.release()
                    if term or trunc:raise RuntimeError('Raw diagnostic timing/outcome guard')
                finally:env.clock.freeze()
                obs,_,_,_,info=active(env.env.synchronize);record('raw')
            if payload.get('census'):
                rows=active(backend.documents.read)
                (a.output/'regions.json').write_text(json.dumps(rows,indent=2)+'\n')
            record(f'command_{seq}');seq+=1
        report['status']='complete'
    except BaseException as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        context=getattr(exc,'transition_info',None) or locals().get('info')
        if context:
            report['failure_state']={key:context.get(key) for key in ('diagnostics','game_counter','semantic_phases',
                'truncation_reason','input_applied','input_start_tick','input_release_tick','input_clock','total_elapsed_updates',
                'native_input_timer','input_hold_ui_ticks','fast_input_timing','requested_updates','elapsed_updates',
                'document_pages_visited','document_read_exit_verified')}
        raise
    finally:
        try:
            if env:env.close()
        finally:
            if process:
                stop_instance(process);report['private_process_stopped']=process.poll() is not None
            settings.write_bytes(settings_before)
            report['private_settings_restored']=settings.read_bytes()==settings_before
        report['source_unchanged']={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()}
        report['wall_seconds']=time.monotonic()-started
        report['resources']=guard.report()
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
