"""Bounded live action/door traces using an isolated virtual-controller profile."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

from src.environment.outbreak_env import OutbreakEnv
from src.environment.pcsx2_backend import PineClient, verify_state_hash, Field
from src.environment.semantic_actions import SemanticActionEnv
from src.environment.telemetry_backend import TelemetryBackend
from src.environment.virtual_controller import xinput_reader
from tools.player_door_transition import door_transition


FIELDS = ('tick', 'position_a', 'position_height', 'position_b', 'heading', 'health',
          'virus', 'character', 'equipped', 'action_category', 'action_id', 'action_phase', 'aim_angle',
          'aim_band', 'door_interaction_variant', 'door_traversal_mode',
          'resource_scenario', 'resource_room', 'resource_variant', 'animation_clip', 'difficulty')


class TraceClient:
    def __init__(self, client, emit):
        self.client = client
        self.emit = emit
        self.last = None
        self.previous = None
        self.tag = 'startup'
        self.samples = []
        self.input_reader = None
        self.input_index = None
        self.world_probe = False
        self.last_values = None

    def __getattr__(self, name):
        return getattr(self.client, name)

    def read(self, fields):
        values = self.client.read(fields)
        if 'action_category' in values and 'tick' in values:
            self.last_values = values
            row = {k: values.get(k) for k in FIELDS}
            row['inventory'] = [values.get(f'inventory_{i}') for i in range(9)]
            row['door_detector'] = door_transition(values)
            row['ui'] = {k: values.get(k) for k in ('ui_kind','ui_kind_start','ui_active','ui_active_start','ui_submenu','ui_submenu_start')}
            row['terminal_raw']={k:values.get(k) for k in ('success_raw','failure_candidate_raw','score')}
            if self.world_probe:
                row['enemies']=[dict(slot=i,**{k:values.get(f'enemy_{i}_{k}') for k in
                    ('type','variant','a','height','b','health','action_category','action_id','action_phase','target_pointer')})
                    for i in range(50) if values.get(f'enemy_{i}_allocated') and
                    all(values.get(f'enemy_{i}_{k}')==values.get(f'enemy_{i}_{k}_start')
                        for k in ('allocated','type','action_category','action_id','action_phase'))]
                row['held_items']=[dict(slot=i,entry=values.get(f'inventory_{i}'),
                    appearance=values.get(f'item_{values.get(f"inventory_{i}")}_appearance'),
                    uses=values.get(f'item_{values.get(f"inventory_{i}")}_uses')) for i in range(9)]
            pointer=values.get('ui_probe_episode_results_pointer')
            if isinstance(pointer,int) and pointer==values.get('ui_probe_episode_program_pointer') and 0x100000<=pointer<=0x1fffa00 and pointer%4==0:
                more=self.client.read([Field('result_state',pointer,'u8'),Field('result_substate',pointer+1,'u8'),
                    Field('result_state_guard',pointer,'u8'),Field('result_pointer_guard',0x898B80,'u32'),
                    Field('program_pointer_guard',0x3009B4,'u32')])
                row['result_metadata']=more
            row.update({k: v for k, v in values.items() if k.startswith('ui_probe_')})
            if self.input_reader is not None:
                row['virtual_input'] = self.input_reader(self.input_index)
            self.last = row
            if row != self.previous:
                self.emit(dict(event='sample', tag=self.tag, state=row), quiet=True)
                self.samples.append(row)
                self.previous = row
        return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=900)
    parser.add_argument('--ui-probe', action='store_true')
    parser.add_argument('--world-probe', action='store_true')
    parser.add_argument('--episode-probe', action='store_true')
    args = parser.parse_args()
    if not args.live:
        parser.error('Explicit --live required; uses controller input and loads the configured save')
    if not 1 <= args.seconds <= 1800:
        parser.error('Duration must be1..1800 seconds')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    verify_state_hash(config['reset'])
    commands = queue.Queue()
    backend = env = client = None
    started = time.monotonic()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as log:
        def emit(value, quiet=False):
            row = dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
                       monotonic_seconds=time.monotonic()-started, **value)
            line = json.dumps(row, allow_nan=False)
            log.write(line+'\n')
            log.flush()
            if not quiet:
                print(line, flush=True)

        def incoming():
            for line in sys.stdin:
                commands.put(line)
            commands.put('quit')

        try:
            client = TraceClient(PineClient(config.get('port', 28011)), emit)
            backend = TelemetryBackend(config, client=client)
            backend.fields.append(Field('ui_probe_clock',0x300974,'u32'))
            backend.fields.append(Field('difficulty',0x4DB44A,'u8'))
            if args.episode_probe:
                for name,address,kind in (
                    ('selected_actor',0x4DB3AD,'u8'),('clear_request',0x4DB3B9,'u8'),
                    ('finish_request',0x4DB3B8,'u8'),('global_mode',0x300972,'u8'),
                    ('global_stage',0x30097B,'u8'),('global_flags',0x300770,'u16'),
                    ('results_pointer',0x898B80,'u32'),('player_target',0x4C5E34,'u32'),
                    ('player_status',0x4C69C8,'u32'),('program_pointer',0x3009B4,'u32')):
                    backend.fields.append(Field('ui_probe_episode_'+name,address,kind))
            if args.ui_probe:
                backend.fields.extend([Field('ui_probe_flags', 0x300770, 'u16'),
                    Field('ui_probe_mode', 0x300972, 'u8'), Field('ui_probe_state', 0x30097B, 'u8'),
                    Field('ui_probe_pause', 0x4DB3B8, 'u8')])
                for base, size in ((0x4DB3A0, 0x60), (0x7B6C90, 0x40), (0x300940, 0x60)):
                    backend.fields.extend(Field(f'ui_probe_word_{address:08x}', address, 'u32')
                        for address in range(base, base+size, 4))
            client.input_reader = xinput_reader()
            client.input_index = backend.controller.user_index
            client.world_probe = args.world_probe
            env = OutbreakEnv(backend, **config.get('env', {}))
            emit(dict(event='ready', virtual_index=backend.controller.user_index,
                      slot=config['reset']['slot']))
            threading.Thread(target=incoming, daemon=True).start()
            while time.monotonic()-started < args.seconds:
                try:
                    line = commands.get(timeout=.25).strip()
                except queue.Empty:
                    continue
                if line == 'quit':
                    break
                if line == 'read':
                    backend.read()
                    emit(dict(event='read', state=client.last))
                    continue
                if line == 'reset':
                    client.tag = 'reset'
                    env.reset()
                    emit(dict(event='reset', state=client.last))
                    continue
                command = json.loads(line)
                client.tag = command.get('tag', command.get('name', 'raw'))
                client.samples = []
                if command.get('command')=='observe':
                    seconds=command.get('seconds',1)
                    if not isinstance(seconds,(int,float)) or not 0<seconds<=180:raise ValueError('Observe duration must be0..180s')
                    backend.release();until=min(started+args.seconds,time.monotonic()+seconds)
                    while time.monotonic()<until:
                        backend.read();time.sleep(.03)
                    emit(dict(event='observed',tag=client.tag,state=client.last));continue
                if command.get('command')=='observe_until':
                    seconds=command.get('seconds',30);field=command.get('field')
                    if field not in FIELDS or not isinstance(seconds,(int,float)) or not 0<seconds<=120:
                        raise ValueError('Observe-until needs a trace field and duration0..120s')
                    backend.release();until=min(started+args.seconds,time.monotonic()+seconds);matched=False
                    while time.monotonic()<until:
                        backend.read()
                        if client.last.get(field)==command.get('value'):matched=True;break
                        time.sleep(.02)
                    emit(dict(event='observed_until',tag=client.tag,matched=matched,state=client.last));continue
                if command.get('command')=='episode_until_end':
                    seconds=command.get('seconds',300)
                    if not isinstance(seconds,(int,float)) or not 0<seconds<=600:raise ValueError('Episode duration must be0..600s')
                    deadline=min(started+args.seconds,time.monotonic()+seconds)
                    while time.monotonic()<deadline:
                        result=env.step(np.zeros(9,dtype=np.int64))
                        if result[2] or result[3]:
                            emit(dict(event='episode_done',tag=client.tag,reward=result[1],terminated=result[2],
                                truncated=result[3],info=result[4],state=client.last))
                            env.reset();emit(dict(event='episode_reset',tag=client.tag,state=client.last));break
                    else:emit(dict(event='episode_observation_limit',tag=client.tag,state=client.last))
                    continue
                if command.get('command')=='inspect':
                    backend.read();values=client.last_values
                    rid='%03d%02d%02d'%tuple(values['resource_'+k] for k in ('scenario','room','variant'))
                    room=backend.encoder.scenario.get('rooms',{}).get(rid,{})
                    items=[]
                    for i in range(1,backend.encoder.item_count+1):
                        p=f'item_{i}_';a,b=values.get(p+'a'),values.get(p+'b')
                        if values.get(p+'allocated') and values.get(p+'collected')==0 and backend.encoder.inside(room,a,b):
                            items.append(dict(entry=i,**{k:values.get(p+k) for k in ('appearance','behavior','uses','a','b')}))
                    emit(dict(event='inspection',state=client.last,items=items,
                        doors={k:v for k,v in values.items() if k.startswith('door_')},
                        difficulty_raw=values.get('difficulty')));continue
                if command.get('command')=='checkpoint':
                    from tools.private_checkpoint import save_checkpoint
                    backend.release()
                    checkpoint=save_checkpoint(client,config,command.get('slot',9),args.output.parent/'private_checkpoints')
                    emit(dict(event='checkpoint',state=client.last,**checkpoint));continue
                if command.get('command')=='target_metadata':
                    backend.read();player=0x4C5E10
                    fields=[Field('player_type',player+2,'u8'),Field('player_weapon_class',player+0xCB8,'u16')]
                    for slot in (46,47,48,49):
                        base=0x44DE90+slot*0xDB0
                        fields.extend([Field(f'actor_{slot}_field34',base+0x34,'u32'),
                                       Field(f'actor_{slot}_fieldCB0',base+0xCB0,'u8')])
                        for name,address in (('A',0x3D0BC0),('B',0x3CFC20)):
                            fields.extend([Field(f'actor_{slot}_distance_{name}',address+slot*8,'f32'),
                                           Field(f'actor_{slot}_blocked_{name}',address+slot*8+6,'u8')])
                    values=client.read(fields)
                    weapon=values['player_weapon_class']
                    if 0<weapon<256:
                        values.update(client.read([Field('weapon_range_raw',0x77567A+weapon*0x44,'u8')]))
                    emit(dict(event='target_metadata',state=client.last,metadata=values,
                              semantics='Candidate eligibility fields from cached static analysis; not independently confirmed'))
                    continue
                if command.get('reset'):
                    env.reset()
                if env._last is None or env._needs_reset:
                    raise RuntimeError('Reset required before a command')
                env.synchronize()
                before = client.last
                emit(dict(event='command_begin', command=command, state=before))
                outcomes = []
                if command.get('command') == 'escape_grab':
                    mode = command.get('mode', 'cancel_direction')
                    limit = command.get('updates', 240)
                    if mode not in ('neutral', 'cancel_direction') or type(limit) is not int or not 1 <= limit <= 360:
                        raise ValueError('Escape diagnostic requires neutral/cancel_direction and1..360 updates')
                    if [before['action_category'], before['action_id']] != [5, 1]:
                        raise RuntimeError('Escape diagnostic requires the observed5/1 grab context')
                    pattern = ([3,0,0,1,0,0,0,0,0], [0]*9,
                               [4,0,0,1,0,0,0,0,0], [0]*9)
                    env.updates_per_action = 1
                    released = False
                    for i in range(limit):
                        action = pattern[i % 4] if mode == 'cancel_direction' else [0]*9
                        result = env.step(np.asarray(action, dtype=np.int64))
                        if result[2] or result[3] or client.last['health'] < 500:
                            break
                        if [client.last['action_category'], client.last['action_id']] == [1, 0]:
                            released = True
                            break
                    outcomes.append(dict(diagnostic_escape_mode=mode, idle_release_observed=released,
                                         escape_causal_verified=False, iterations=i+1,
                                         health_before=before['health'], health_after=client.last['health']))
                elif command.get('command') == 'prepare_target_setup':
                    action=np.zeros(9,dtype=np.int64);action[6]=1
                    deadline=min(started+args.seconds,time.monotonic()+15)
                    backend.set_extra_buttons([])
                    try:
                        backend.apply(action)
                        while True:
                            snap=env._validate(backend.read());d=snap.diagnostics or {}
                            if snap.success or snap.failure or d.get('control_blocked') is not False:
                                raise RuntimeError('Target setup left live controllable gameplay')
                            if d.get('player_action_valid') and d.get('player_action')==[2,1,13]:break
                            if time.monotonic()>=deadline:raise TimeoutError('Weapon ready setup timed out')
                            time.sleep(.002)
                        backend.set_extra_buttons(['BACK']);backend.apply(action);time.sleep(.07)
                        backend.set_extra_buttons([]);backend.apply(action);backend.read()
                        if client.last['ui'].get('ui_kind')!=4:raise RuntimeError('Target setup did not pause')
                        outcomes.append(dict(weapon_ready_paused=True))
                    finally:backend.set_extra_buttons([]);backend.release()
                elif command.get('command') == 'target_cycles':
                    cycles = command.get('cycles', 3)
                    min_health=command.get('min_health',500)
                    if type(min_health) is not int or not 1<=min_health<=500:
                        raise ValueError('Target-cycle health guard must be1..500')
                    if not isinstance(cycles, int) or isinstance(cycles, bool) or not 1 <= cycles <= 6:
                        raise ValueError('Target cycles must be1..6')
                    command_deadline = min(started+args.seconds, time.monotonic()+15)
                    start_room = before['resource_room']
                    targets = []
                    def held_wait(updates, ready=False):
                        start_tick = client.last['tick']
                        previous = start_tick
                        while True:
                            if time.monotonic() >= command_deadline:
                                raise TimeoutError('Continuous target-cycle guard reached')
                            snap = env._validate(backend.read())
                            state = client.last
                            d = snap.diagnostics or {}
                            if (state['health'] < min_health or state['resource_room'] != start_room or
                                    d.get('control_blocked') is not False or
                                    d.get('ui', {}).get('kind') != 0 or
                                    d.get('ui', {}).get('valid') is not True):
                                raise RuntimeError('Continuous target-cycle context became unsafe')
                            if state['tick'] < previous:
                                raise RuntimeError('Counter reset during continuous target cycle')
                            previous = state['tick']
                            prepared = d.get('player_action_valid') is True and d.get('player_action') == [2, 1, 13]
                            if state['tick']-start_tick >= updates and (not ready or prepared):
                                break
                            time.sleep(.002)
                    action = np.zeros(9, dtype=np.int64)
                    action[6] = 1
                    backend.set_extra_buttons([])
                    try:
                        backend.apply(action)
                        held_wait(24, ready=True)
                        targets.append(client.last.get('ui_probe_episode_player_target'))
                        for _ in range(cycles):
                            action[5] = 1
                            backend.apply(action)
                            held_wait(6)
                            action[5] = 0
                            backend.apply(action)
                            held_wait(6)
                            targets.append(client.last.get('ui_probe_episode_player_target'))
                        outcomes.append(dict(diagnostic_continuous_r1=True, targets=targets))
                    finally:
                        backend.release()
                elif command.get('command') == 'wall_button':
                    hold=command.get('seconds',.1)
                    if not isinstance(hold,(float,int)) or not .05<=hold<=.3:
                        raise ValueError('Wall button duration must be0.05..0.3 seconds')
                    backend.set_extra_buttons(command.get('extra',[]))
                    try:
                        backend.apply(np.asarray(command.get('action',[0]*9),dtype=np.int64))
                        until=time.monotonic()+hold
                        while time.monotonic()<until:
                            backend.read();time.sleep(.01)
                    finally:backend.release()
                    outcomes.append(dict(diagnostic_wall_button=True,seconds=hold))
                elif command.get('command') == 'navigate':
                    if env._last.diagnostics.get('ui',{}).get('kind')!=0:
                        raise RuntimeError('Navigation requires gameplay; close the saved pause/inventory menu first')
                    waypoints = command.get('waypoints', [])
                    if not 1 <= len(waypoints) <= 8:
                        raise ValueError('Navigation needs1..8 explicit waypoints')
                    stalled_limit = command.get('stalled_limit', 8)
                    if type(stalled_limit) is not int or not 1 <= stalled_limit <= 8:
                        raise ValueError('Navigation stall limit must be1..8')
                    nav_deadline = min(started+args.seconds, time.monotonic()+90)
                    for target in waypoints:
                        best = float('inf')
                        stalled = 0
                        for attempt in range(100):
                            env.synchronize()
                            state = client.last
                            if state['health'] < 500 or time.monotonic() >= nav_deadline:
                                raise RuntimeError('Navigation health/time guard reached')
                            if state['resource_room'] != command['room']:
                                break
                            da, db = target[0]-state['position_a'], target[1]-state['position_b']
                            distance = math.hypot(da, db)
                            if distance <= command.get('tolerance', 80):
                                break
                            desired = math.atan2(da, db)*65536/(2*math.pi)
                            error = (desired-state['heading']+32768)%65536-32768
                            turn = abs(error) > 2500
                            direction = (3 if error > 0 else 4) if turn else 1
                            env.updates_per_action = min(6, max(1, int(abs(error)/1000))) if turn else min(30, max(12, int(distance/9)))
                            action = [direction, 0, 0, int(not turn), 0, 0, 0, 0, 0]
                            emit(dict(event='navigation_step', tag=client.tag, target=target,
                                distance=distance, heading_error=error, action=action,
                                updates=env.updates_per_action), quiet=True)
                            result = env.step(np.asarray(action, dtype=np.int64))
                            outcomes.append(result[-1])
                            if result[2] or result[3] or result[-1].get('traversal_wait_updates'):
                                break
                            if not turn:
                                stalled = stalled+1 if distance > best-10 else 0
                                best = min(best, distance)
                                if stalled >= stalled_limit:
                                    emit(dict(event='navigation_stalled', tag=client.tag, target=target))
                                    break
                        else:
                            raise RuntimeError('Navigation iteration guard reached')
                        if client.last['resource_room'] != command['room'] or stalled >= stalled_limit:
                            break
                elif command.get('command') == 'semantic':
                    wrapper = SemanticActionEnv(env, timing=command.get('timing'),
                        max_seconds=command.get('max_seconds',10),
                        stop_requested=lambda: time.monotonic()-started >= args.seconds)
                    names = [r['name'] for r in wrapper.catalog['actions']]
                    result = wrapper.step(names.index(command['name']))
                    outcomes.append(result[-1])
                elif command.get('command') == 'sequence':
                    phases = command.get('phases', [])
                    if not 1 <= len(phases) <= 12:
                        raise ValueError('Sequence needs1..12 phases')
                    for i, phase in enumerate(phases):
                        if time.monotonic()-started >= args.seconds:
                            raise TimeoutError('Session duration exceeded')
                        hold = phase.get('updates', 4)
                        if not isinstance(hold, int) or not 1 <= hold <= 120:
                            raise ValueError('Hold must be1..120 counter units')
                        emit(dict(event='phase_begin', tag=client.tag, index=i, phase=phase))
                        backend.set_extra_buttons(phase.get('extra', []))
                        env.updates_per_action = hold
                        result = env.step(np.asarray(phase['action'], dtype=np.int64))
                        outcomes.append(result[-1])
                        if result[2] or result[3]:
                            break
                else:
                    raise ValueError('Unknown command')
                backend.release()
                settle = command.get('settle', 1.)
                if not isinstance(settle, (int, float)) or not 0 <= settle <= 5:
                    raise ValueError('Settle must be0..5 wall seconds')
                until = time.monotonic()+settle
                while time.monotonic() < until:
                    backend.read()
                    time.sleep(.01)
                states = client.samples
                actions = sorted({(s['action_category'], s['action_id'], s['action_phase']) for s in states})
                emit(dict(event='command_done', tag=client.tag, before=before, after=client.last,
                    actions_seen=actions, aim_range=[min(s['aim_angle'] for s in states),
                        max(s['aim_angle'] for s in states)] if states else None,
                    blocked_samples=sum(s['door_detector']['active'] is True for s in states),
                    outcomes=outcomes))
        except BaseException as exc:
            emit(dict(event='failed', error=f'{type(exc).__name__}: {exc}'))
            raise
        finally:
            try:
                if env:
                    try:
                        client.tag = 'cleanup_reset'
                        env.reset()
                        emit(dict(event='restored', state=client.last))
                    finally:
                        env.close()
                elif backend:
                    backend.close()
                elif client:
                    client.close()
            finally:
                verify_state_hash(config['reset'])
                emit(dict(event='closed', save_file_unchanged=True))


if __name__ == '__main__':
    main()
