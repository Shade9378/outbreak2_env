"""Guarded code-referenced notebook viewer and collection signals."""
from src.environment.pcsx2_backend import Field


def read_state(client):
    fields=[Field('files',0x4DA160,'u32'),Field('events',0x3D4EFC,'u32'),
        Field('world_events',0x3D4EF8,'u32'),
        Field('pointer',0x7B6548,'u32'),Field('mode',0x7BAA7E,'u8'),Field('tab',0x7B6CA0,'u8'),
        Field('kind',0x7B6CA4,'u8'),Field('active',0x4DB3AE,'u8'),Field('room',0x30095C,'u16'),
        Field('gate_allocated',0x3D2ED0,'u8'),Field('gate_type',0x3D2ED2,'u8'),
        Field('gate_phase',0x3D2ED4,'u8'),Field('gate_choice',0x3D2EDC,'i16'),
        Field('gate_delay',0x3D2EE0,'u16'),Field('gate_handler',0x3D2EEC,'u32'),
        Field('gate_message',0x3D2F30,'u32'),Field('gate_event',0x3D2F34,'u32')]
    first=client.read(fields);detail={}
    if first['kind']==1 and first['active']==1 and first['tab']==3 and first['mode']==2:
        pointer=first['pointer']
        if not 0x10000<=pointer<0x2000000-0x3AC0:raise RuntimeError('Invalid document manager pointer')
        detail=client.read([Field('document_id',pointer+0x3A97,'u8'),Field('page',pointer+0x3A9F,'u8'),
            Field('page_count',pointer+0x3A9E,'u8')])
    last=client.read(fields)
    valid=all(first[key]==last[key] for key in first if key!='gate_delay' and (last['room']==3 or not key.startswith('gate_')))
    visible=bool(detail and valid)
    gate_question=bool(valid and last['room']==3 and last['gate_allocated']==1 and
        last['gate_type']==0 and last['gate_handler']==0x732710 and last['gate_message']==3 and
        last['gate_event']==33 and last['gate_phase']==1)
    return dict(valid=valid,notebook_owned=bool(last['files']&4),joseph_event=bool(last['events']&128),
        document_visible=visible,document_id=detail.get('document_id'),page=detail.get('page'),page_count=detail.get('page_count'),
        gate_prompt_visible=gate_question,gate_choice=last['gate_choice'] if gate_question else None,
        gate_prompt_ready=gate_question and last['gate_delay']==0,
        gate_solved=bool(last['world_events']&1),raw=last)
