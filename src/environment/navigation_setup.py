"""Opt-in private-emulator actor and pooled-pickup ablation with reset verification."""
from pathlib import Path
import hashlib
import json
import struct
import time
import psutil
from src.environment.pcsx2_backend import Field
from src.environment.telemetry_backend import TelemetryBackend


def setup_fields():
    fields=[Field('resource_room_start',0x30095C,'u16')]
    for slot in range(50):
        base=0x44DE90+slot*0xDB0
        for name,offset,kind in [('allocated',0,'u8'),('type',3,'u8'),('slot',6,'u8'),
                ('handler',0x14,'u32'),('collision',0x115,'u8'),('flags',0xCB0,'u32')]:
            fields.append(Field(f'e{slot}_{name}',base+offset,kind))
    for slot in range(1,256):
        base=0x3E1C60+(slot-1)*0x3C
        for name,offset,kind in [('allocated',-4,'u8'),('entry',0,'u8'),('collected',0x24,'u8')]:
            fields.append(Field(f'i{slot}_{name}',base+offset,kind))
    for slot in range(64):
        base=0x4065E0+slot*0x40
        fields.extend([Field(f'c{slot}_owner',base+8,'u32'),Field(f'c{slot}_state',base+0xC,'u8')])
    fields.extend([Field('tick',0x830D08,'f32'),Field('ui_tick',0x300974,'u32'),Field('health',0x4C6350,'u16'),
        Field('file_event_word',0x3D4EFC,'u32'),Field('resource_room',0x30095C,'u16')])
    return fields


class NavigationSetupBackend(TelemetryBackend):
    def __init__(self,config,**kwargs):
        setup=config.get('navigation_setup',{})
        if setup.get('version')!='private_navigation_ablation_v1':raise ValueError('Unknown navigation setup')
        from src.environment.parallel_instance import validate_parallel_endpoint
        validate_parallel_endpoint(config)
        if config.get('input_backend')!='local_shared' or config.get('player',1)!=1:
            raise ValueError('Ablation requires owned local-input instance and player 1')
        self.setup_enabled=False;self.setup_generation=0;self.setup_events=[];self.setup_input_interruptions={}
        self.setup_fields=setup_fields()
        self.documents=None;self.document_status=None;self.document_verified=False
        if setup.get('documents') not in (None,'joseph_only'):raise ValueError('Unknown document ablation')
        super().__init__(config,**kwargs)
        if setup.get('documents')=='joseph_only':
            from src.environment.document_pickups import DocumentWhitelist
            self.documents=DocumentWhitelist(self.client,lambda address,value:self.write(address,value,'B'))
            evidence=setup.get('document_evidence')
            if evidence:
                raw=Path(evidence['path']).read_bytes();proof=json.loads(raw)
                if hashlib.sha256(raw).hexdigest()!=evidence['sha256'] or proof.get('status')!='complete' or not proof.get('notebook_pickup_verified'):
                    raise ValueError('Notebook ablation evidence is invalid')
                self.document_verified=True

    def identity(self):
        owned=self.config['owned_process'];proc=psutil.Process(owned['pid'])
        if abs(proc.create_time()-owned['created'])>.01 or Path(proc.exe()).resolve()!=Path(owned['executable']).resolve():
            raise RuntimeError('Private ablation process identity mismatch')
        if self.config.get('parallel_worker') and not any(c.status==psutil.CONN_LISTEN and c.laddr.port==self.config['port'] for c in proc.net_connections(kind='tcp')):
            raise RuntimeError('Private ablation PINE port is not owned by its registered process')
        if self.client.game_id()!='SLUS-20984':raise RuntimeError('Ablation game mismatch')

    def write(self,address,value,kind):
        if self.client._request(struct.pack('<BI'+kind,4 if kind=='B' else 6,address,value)):
            raise RuntimeError('Unexpected ablation write response')

    def reset(self):
        self.setup_enabled=False;self.setup_input_interruptions={}
        if self.documents is not None:self.documents.key=None;self.documents.audit=[]
        super().reset()
        self.setup_generation+=1
        self.suppress()
        self.setup_enabled=True
        return self.read()

    def suppress(self):
        self.identity();before=self.client.read(self.setup_fields)
        if self.terminal_zoo_room() and 4 in (before['resource_room_start'],before['resource_room']):return
        actors=[slot for slot in range(50) if before[f'e{slot}_allocated']]
        items=[slot for slot in range(1,256) if before[f'i{slot}_allocated'] and
            before[f'i{slot}_entry']==slot and before[f'i{slot}_collected']==0]
        if not actors and not items:return
        if any(before[f'e{slot}_slot']!=slot or before[f'e{slot}_type']!=1 or
                before[f'e{slot}_handler']!=0x6C69D0 for slot in actors):
            raise RuntimeError('Ablation encountered an unverified actor type; stop instead of claiming enemy-free')
        controller=getattr(self,'controller',None)
        if getattr(controller,'duration',0):
            interruptions=getattr(self,'setup_input_interruptions',{})
            interruptions[controller.packet]=dict(reason='navigation_setup_suppression',tick=before['tick'],
                ui_tick=before['ui_tick'],reset_generation=self.setup_generation)
            self.setup_input_interruptions=dict(list(interruptions.items())[-32:])
        self.release()
        for slot in actors:
            base=0x44DE90+slot*0xDB0
            self.write(base+0x115,before[f'e{slot}_collision']|1,'B')
            self.write(base+0xCB0,before[f'e{slot}_flags']|0x209,'I')
        for slot in items:self.write(0x3E1C60+(slot-1)*0x3C+0x24,1,'B')
        if actors:
            loading_cleanup=bool(getattr(self,'config',{}).get('notebook_gate'))
            deadline=time.monotonic()+(15 if loading_cleanup else 3)
            while True:
                if getattr(self,'native_boundary',False) and self.controller.boundary:self.boundary_advance()
                clock=self.client.read([Field('tick',0x830D08,'f32'),Field('ui_tick',0x300974,'u32')])
                ui_delta=(clock['ui_tick']-before['ui_tick'])&0xffffffff
                if clock['tick']-before['tick']>=12 or loading_cleanup and 24<=ui_delta<0x10000000:break
                if time.monotonic()>deadline:raise TimeoutError(f'Ablation cleanup clocks stalled: {before["tick"]}/{before["ui_tick"]} => {clock}')
                time.sleep(.002)
            for slot in actors:self.write(0x44DE90+slot*0xDB0,0,'B')
        after=self.client.read(self.setup_fields)
        owners={0x44DE90+slot*0xDB0 for slot in actors}
        if any(after[f'e{slot}_allocated'] for slot in actors) or any(after[f'i{slot}_collected']==0 for slot in items):
            raise RuntimeError('Ablation readback failed')
        if any(after[f'c{slot}_owner'] in owners and after[f'c{slot}_state'] for slot in range(64)):
            raise RuntimeError('Ablation left active attack registrations')
        if after['health']!=before['health'] or after['file_event_word']!=before['file_event_word']:
            raise RuntimeError('Ablation changed player HP or file-event word')
        self.setup_events.append(dict(reset_generation=self.setup_generation,removed_actors=actors,
            removed_pooled_pickups=items,health_before=before['health'],health_after=after['health'],
            file_event_word_unchanged=True))
        self.setup_events=self.setup_events[-8:]

    def input_interruption(self,packet):return getattr(self,'setup_input_interruptions',{}).get(packet)

    def terminal_zoo_room(self):
        task=getattr(self,'config',{}).get('learning_objective',{}).get('task',{})
        return task.get('success_mode')=='zoo_entry' and task.get('zoo_room')==4

    def read(self):
        if self.setup_enabled:self.suppress()
        snapshot=super().read()
        terminal_readonly=self.terminal_zoo_room() and snapshot.diagnostics.get('room')==4
        if self.setup_enabled and self.documents is not None and not terminal_readonly:
            if snapshot.diagnostics.get('control_blocked') is False:
                self.document_status=self.documents.apply()
                if self.document_status['room']!=snapshot.diagnostics.get('room') or self.document_status.get('disabled_this_read'):
                    snapshot=super().read()
            else:self.document_status=None
        notebook_state=None
        if self.config.get('notebook_gate'):
            from src.environment.notebook_gate_state import read_state
            state=read_state(self.client)
            notebook_state=state
            snapshot.diagnostics=dict(snapshot.diagnostics or {},notebook_gate=state)
            if state.get('document_visible'):
                snapshot.diagnostics['ui']=dict(snapshot.diagnostics['ui'],name='document',file_id=state['document_id'],page=state['page'])
        if self.document_verified and snapshot.diagnostics.get('room')==1 and snapshot.diagnostics.get('control_blocked') is False and not (notebook_state or {}).get('notebook_owned'):
            if not self.document_status or not self.document_status['notebook_present'] or not self.document_status['notebook_enabled']:
                raise RuntimeError('Joseph notebook trigger was not preserved in restaurant')
        snapshot.diagnostics=dict(snapshot.diagnostics or {},navigation_setup=dict(
            version='private_navigation_ablation_v1',reset_generation=self.setup_generation,
            events=list(self.setup_events),documents=self.document_status,
            scripted_document_whitelist_verified=self.document_verified))
        if terminal_readonly:snapshot.diagnostics['navigation_setup']['terminal_room_readonly']=True
        return snapshot
