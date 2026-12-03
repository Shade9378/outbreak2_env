"""Rich telemetry backend; optional signals must be explicitly configured."""
import json
from pathlib import Path
import struct
import time
import numpy as np
from gymnasium import spaces
from src.environment.actions import apply as apply_action
from src.environment.observations import ObservationEncoder,ROOT,SCHEMA,room_id
from src.environment.pcsx2_backend import Pcsx2Backend,Field,condition_field,matches,FORMATS
from src.environment.outbreak_env import Snapshot
from tools.player_door_transition import door_transition
from tools.ui_context import ui_context
from src.environment.episode_signals import PROFILE,fields as episode_fields,result_pointer,interpret,profile_verified


def telemetry_fields(player=1,item_count=255):
    if not 1<=player<=4 or not 0<=item_count<=255:raise ValueError('Invalid player or item count')
    delta=(player-1)*0x1100;fields=[]
    def add(name,address,kind='u8'):fields.append(Field(name,address,kind))
    add('tick_start',0x830D08,'f32')
    add('ui_kind_start',0x7B6CA4);add('ui_active_start',0x4DB3AE);add('ui_submenu_start',0x7B6CA2)
    for key,address in [('scenario',0x30095A),('room',0x30095C),('variant',0x30095E)]:
        add('resource_'+key+'_start',address,'u16')
    control=[('player_allocated',0x4C5E10),('action_category',0x4C5E18),('action_id',0x4C5E19),('action_phase',0x4C5E1A),
             ('door_interaction_variant',0x4C68C9),('door_traversal_mode',0x4C68CA)]
    for n,a in control:add(n+'_start',a+delta)
    for n,a,k in [('position_a',0x4C5E48,'f32'),('position_height',0x4C5E4C,'f32'),('position_b',0x4C5E50,'f32'),
                  ('health',0x4C6350,'u16'),('virus',0x4C69D4,'u32'),('heading',0x4C5EA2,'i16'),
                  ('character',0x4C69C0,'u8'),('equipped',0x4C6A9C,'u8'),('aim_angle',0x4C69F0,'i16'),
                  ('aim_band',0x4C69F5,'u8'),('animation_selector',0x4C6330,'u16'),('animation_clip',0x4C6002,'u16'),
                  ('paired_mode',0x4C635B,'u8')]:add(n,a+delta,k)
    for n,a in control:add(n,a+delta)
    for i in range(4):add(f'status_{i}',0x4C69C8+delta+i)
    for i in range(9):add(f'inventory_{i}',0x4C6AA4+delta+i)
    for i in range(50):
        base=0x44DE90+i*0xDB0;p=f'enemy_{i}_'
        guards=[('allocated',0,'u8'),('type',3,'u8'),('action_category',8,'u8'),('action_id',9,'u8'),
                ('action_phase',10,'u8'),('behavior_handler',0x14,'u32')]
        for n,off,k in guards:add(p+n+'_start',base+off,k)
        for n,off,k in [('a',0x38,'f32'),('height',0x3C,'f32'),('b',0x40,'f32'),('heading',0x92,'i16'),
                        ('health',0x540,'i16'),('variant',0xBD2,'u16'),('animation_selector',0x520,'u16'),
                        ('animation_clip',0x1F2,'u16'),('flags',0x546,'u16'),('target_pointer',0x24,'u32')]:add(p+n,base+off,k)
        for n,off,k in guards:add(p+n,base+off,k)
    for i in range(1,item_count+1):
        base=0x3E1C60+(i-1)*0x3C;p=f'item_{i}_'
        guards=[('allocated',-4,'u8'),('entry',0,'u8'),('appearance',2,'u16'),('behavior',0x27,'u8')]
        for n,off,k in guards:add(p+n+'_start',base+off,k)
        for n,off,k in [('a',4,'f32'),('b',12,'f32'),('uses',0x20,'u16'),('collected',0x24,'u8')]:add(p+n,base+off,k)
        for n,off,k in guards:add(p+n,base+off,k)
    for i in range(9):add(f'inventory_{i}_end',0x4C6AA4+delta+i)
    for key,address in [('scenario',0x30095A),('room',0x30095C),('variant',0x30095E)]:add('resource_'+key,address,'u16')
    add('ui_kind',0x7B6CA4);add('ui_active',0x4DB3AE);add('ui_submenu',0x7B6CA2)
    add('ui_tick',0x300974,'u32')
    add('tick',0x830D08,'f32');add('score',0x3D4EB4,'u32');add('success_raw',0x3D4EF6);add('failure_candidate_raw',0x4DB437)
    for suffix in ('_start',''):
        for name,address,kind in (('objective_word0',0x3D4EF8,'u32'),('objective_word1',0x3D4EFC,'u32'),('objective_denominator',0x3D4F04,'u8')):
            add(name+suffix,address,kind)
    return fields


class TelemetryBackend(Pcsx2Backend):
    def __init__(self,config,*,client=None,controller=None):
        self.mode=config.get('action_mode','tank')
        self.raw_menu_buttons=config.get('raw_menu_buttons',False)
        self.exclude_raw_pause=config.get('exclude_raw_pause',False)
        if self.mode not in ('tank','modern'):raise ValueError('Unknown action mode')
        reward=config.get('env',{}).get('reward_mode','zero')
        required=('success_condition','failure_condition','results_ready') if reward=='game_score' else ('success_condition','failure_condition') if reward=='outcome' else ()
        aliases={'success_condition':'success','failure_condition':'failure','results_ready':'results'}
        if any(not profile_verified(config,aliases[k]) and (not config.get(k) or config[k].get('verified') is not True) for k in required):
            raise ValueError('Reward mode requires verified outcome/results conditions: '+', '.join(required))
        path=Path(config.get('scenario_file',ROOT/'derived/wild_things_scenario.json'))
        self.encoder=ObservationEncoder(json.loads(path.read_text(encoding='utf-8')),
            config.get('map_resolution',32),config.get('item_count',255))
        fields=telemetry_fields(config.get('player',1),self.encoder.item_count)
        if config.get('episode_profile'):
            if config['episode_profile'].get('name')!=PROFILE:raise ValueError('Unknown episode profile')
            fields.extend(episode_fields(Field))
        for key in ('success_condition','failure_condition','results_ready'):
            if config.get(key):fields.append(condition_field(key,config[key]))
        for f in fields:
            if f.kind not in FORMATS or not 0<=f.address<=0x2000000-struct.calcsize(FORMATS[f.kind][1]):
                raise ValueError('Telemetry field outside the supported layout')
        self.rich_fields=fields
        self.player_pointer=0x4C5E10+(config.get('player',1)-1)*0x1100
        super().__init__(config,client=client,controller=controller)
        try:
            from src.environment.input_guard import validate_input_guard
            validate_input_guard(config,getattr(self.controller,'user_index',None))
        except BaseException:
            self.close();raise
        self.fields=fields;self.observation_shapes=self.encoder.shapes
        self.observation_schema=self.encoder.description()
        buttons=(9 if self.exclude_raw_pause else 10) if self.raw_menu_buttons else 8
        if self.mode=='modern':
            self.action_space=spaces.Box(np.array([-1,-1]+[0]*buttons,np.float32),np.ones(2+buttons,np.float32))
        else:self.action_space=spaces.MultiDiscrete([9]+[2]*buttons)

    def set_extra_buttons(self,buttons):
        if any(b not in ('START','BACK') for b in buttons):raise ValueError('Unsupported extra button')
        self.extra_buttons=tuple(buttons)

    def apply(self,action):
        if self.native_boundary:
            mask=0
            for button in getattr(self,'extra_buttons',()):mask|=int(getattr(self.controller.vg.XUSB_BUTTON,'XUSB_GAMEPAD_'+button))
            self.controller.pending_buttons=mask
            try:apply_action(self.controller,action,self.mode,self.raw_menu_buttons,self.exclude_raw_pause)
            finally:self.controller.pending_buttons=0
            return
        apply_action(self.controller,action,self.mode,self.raw_menu_buttons,self.exclude_raw_pause)
        for button in getattr(self,'extra_buttons',()):
            self.controller.pad.press_button(button=getattr(self.controller.vg.XUSB_BUTTON,'XUSB_GAMEPAD_'+button))
        if getattr(self,'extra_buttons',()):self.controller.pad.update()

    def release(self):
        self.extra_buttons=()
        if hasattr(self.controller,'cancel_duration'):self.controller.cancel_duration()
        super().release()

    @property
    def consumer_timing(self):return hasattr(self.controller,'arm_duration')

    @property
    def native_boundary(self):return self.config.get('input_boundary')=='native_poll_gate_v1'

    def boundary_advance(self,updates=1,*,timeout=3):
        if not self.native_boundary or not self.controller.boundary:raise RuntimeError('Native boundary is not armed')
        self.release();self.apply_timed(np.zeros(self.action_space.shape,np.int64),updates,True)
        result=self.controller.boundary_wait(timeout=timeout);self.release();self.controller.boundary_wait()
        return result

    def apply_timed(self,action,updates,ui_clock=False):
        self.controller.arm_duration(updates,ui_clock)
        self.apply(action)
        return self.controller.packet

    def input_timing(self,packet):return self.controller.timing(packet)

    def input_clock(self):
        delta=self.player_pointer-0x4C5E10
        fields=[Field('tick',0x830D08,'f32'),Field('ui_tick',0x300974,'u32'),
            Field('ui_kind_start',0x7B6CA4,'u8'),Field('ui_kind',0x7B6CA4,'u8'),
            Field('failure_candidate',0x4DB437,'u8'),Field('clear_candidate',0x3D4EF6,'u8')]
        controls=[('player_allocated',0x4C5E10),('action_category',0x4C5E18),('action_id',0x4C5E19),('action_phase',0x4C5E1A),
            ('door_interaction_variant',0x4C68C9),('door_traversal_mode',0x4C68CA)]
        for suffix in ('_start',''):
            fields.extend(Field(name+suffix,address+delta,'u8') for name,address in controls)
        values=self.client.read(fields)
        values.update(fast_input_clock=True,control_blocked=door_transition(values)['active'],
            paused_ui=values['ui_kind_start']==values['ui_kind']==4,
            outcome_candidate=bool(values['failure_candidate'] or values['clear_candidate']))
        return values

    def snapshot_values(self):return self.client.read(self.fields)

    def read(self):
        values=self.snapshot_values();rid=room_id(values)
        if (values.get('ui_kind')==values.get('ui_kind_start')==1
                and values.get('ui_active')==values.get('ui_active_start')==1
                and (values.get('ui_submenu') not in (0,1) or values.get('ui_submenu')!=values.get('ui_submenu_start'))):
            ui_fields=[Field(name,address,'u8') for name,address in (
                ('ui_kind_start',0x7B6CA4),('ui_active_start',0x4DB3AE),('ui_submenu_start',0x7B6CA2),
                ('ui_kind',0x7B6CA4),('ui_active',0x4DB3AE),('ui_submenu',0x7B6CA2))]
            captured=self.client.read(ui_fields)
            if captured['ui_kind_start']==captured['ui_kind']==1 and captured['ui_active_start']==captured['ui_active']==1:
                values.update(captured)
        if self.config.get('episode_profile'):
            pointer=result_pointer(values)
            if pointer is not None:
                values.update(self.client.read([Field('episode_result_state',pointer,'u8'),
                    Field('episode_result_score',0x3D4EB4,'u32'),
                    Field('episode_failure_guard',0x4DB437,'u8'),Field('episode_clear_flag_guard',0x3D4EF6,'u8'),
                    Field('episode_result_state_guard',pointer,'u8'),
                    Field('episode_results_pointer_guard',0x898B80,'u32'),
                    Field('episode_program_pointer_guard',0x3009B4,'u32'),
                    Field('episode_result_mode_guard',0x4DB3B9,'u8'),Field('episode_stage_guard',0x30097B,'u8')]))
        room=self.encoder.scenario.get('rooms',{}).get(rid,{})
        extra=[]
        if rid and (not self.config.get('lean_navigation') or self.config.get('notebook_gate')):
            room_number=int(rid[3:5])
            for d in room.get('doors',[]):
                i=d.get('field_0x30_raw')
                if isinstance(i,int) and 0<=i<16:
                    extra.extend([Field(f'door_hp_{room_number}_{i}',0x4C17C0+room_number*0x40+i*2,'i16'),
                                  Field(f'door_phase_{i}',0x4C3801+i*0x60,'u8'),
                                  Field(f'door_activity_{i}',0x4C3804+i*0x60,'u8')])
            if extra:
                extra.extend([Field(f'door_locks_{room_number}',0x4DA300+room_number*0xC,'u16'),
                              Field('room_guard',0x30095C,'u16'),Field('scenario_guard',0x30095A,'u16'),
                              Field('variant_guard',0x30095E,'u16')])
                captured=self.client.read(extra)
                if all(captured[k+'_guard']==values['resource_'+k] for k in ('room','scenario','variant')):values.update(captured)
        return self._snapshot(values)

    def _snapshot(self,values):
        values=dict(values,_player_pointer=self.player_pointer)
        def flag(key):return bool(self.config.get(key) and self.config[key].get('verified') is True and matches(values[key],self.config[key]))
        episode=interpret(values) if self.config.get('episode_profile') else None
        def signal(key,name):return episode[name] if episode and profile_verified(self.config,{'results_ready':'results'}.get(name,name)) else flag(key)
        traversal=door_transition(values)['active']
        event_valid=all(values.get(k) is not None and values.get(k)==values.get(k+'_start') for k in ('objective_word0','objective_word1','objective_denominator'))
        denominator=values.get('objective_denominator',0)
        bits=int(values.get('objective_word0',0))|(int(values.get('objective_word1',0))<<32)
        metadata=getattr(self,'objective_metadata',None)
        if metadata is None:
            metadata=json.loads((ROOT/'derived/completion_event_tables.json').read_text());self.objective_metadata=metadata
        scenario=values.get('resource_scenario');allowed=0;expected=0
        if isinstance(scenario,int) and 0<=scenario<len(metadata['scenario_lookup_u8']):
            table=metadata['tables'][metadata['scenario_lookup_u8'][scenario]]
            allowed=sum(1<<index for index in table['unique_event_ids']);expected=table['denominator']
        event_valid=event_valid and scenario==values.get('resource_scenario_start') and expected==denominator and 1<=denominator<=64 and bits&~allowed==0
        return Snapshot(self.encoder.encode(values),values['tick'],signal('success_condition','success'),signal('failure_condition','failure'),
            values.get('episode_result_score',values['score']),signal('results_ready','results_ready'),dict(schema=SCHEMA,control_blocked=traversal,
                episode=episode,
                room=values.get('resource_room'),snapshot_counter_span=values['tick']-values['tick_start'],
                ui=ui_context(values), player_action=[values.get(k) for k in ('action_category','action_id','action_phase')],
                door_interaction=dict(variant=values.get('door_interaction_variant'),mode=values.get('door_traversal_mode'),
                    coherent=all(values.get(k) is not None and values[k]==values.get(k+'_start') for k in ('door_interaction_variant','door_traversal_mode'))),
                ui_tick=values.get('ui_tick'),
                player_health=values.get('health'),
                player_virus_raw=values.get('virus'),
                objective_events=dict(bits=bits,denominator=denominator,scenario=scenario,valid=bool(event_valid)),
                player_virus_percent=(100*values['virus']/self.encoder.denominators[values['character']]
                    if values.get('virus') is not None and values.get('character') in self.encoder.denominators else None),
                player_action_valid=all(values.get(k) is not None and values[k]==values.get(k+'_start')
                    for k in ('player_allocated','action_category','action_id','action_phase')) and bool(values.get('player_allocated')),
                terminal_signals_verified=all(profile_verified(self.config,name) or (self.config.get(key) or {}).get('verified') is True
                    for key,name in (('success_condition','success'),('failure_condition','failure')))))
