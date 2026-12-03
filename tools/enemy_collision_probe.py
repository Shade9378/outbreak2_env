"""Bounded diagnostics for three code-traced collision definitions.

Read the known 64-record metadata pool, then at most eight matched transforms.
Processing eligibility is not damage activation. No emulator mutations.
"""
import math
from elephant_window_probe import ACTOR_START, STRIDE, COUNT, pointer

DEFINITIONS={0x770510:dict(id=0x53,callback=0x6C69D0,types=(1,),node=11,radius=40,local=(0,0,0)),
             0x770D10:dict(id=0x93,callback=0x6C69D0,types=(1,),node=19,radius=70,local=(0,0,0)),
             0x76FBB0:dict(id=8,callback=0x625910,types=(2,0x41),node=18,radius=30,local=(0,0,30))}
POOL, RECORDS, LIMIT=0x4065E0,64,8


def processing_state(active, gate, delay, lifetime):
    if not active:return 'Registration inactive'
    if gate&1:return 'Removal requested'
    if gate&2:return 'Suppressed'
    if delay:return 'Delayed'
    if lifetime==0:return 'Expiry pending'
    return 'Eligible for collision processing [damage unknown]'


def center(matrix,local):
    if len(matrix)!=16 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in matrix):return None
    if any(abs(sum(matrix[4*i+j]**2 for j in range(3))-1)>0.05 for i in range(3)):return None
    xyz=[matrix[12+i]+sum(local[j]*matrix[4*j+i] for j in range(3)) for i in range(3)]
    return xyz if all(abs(v)<1000000 for v in xyz) else None


def capture(pine,sample):
    owners={}
    for slot in range(COUNT):
        p=f'enemy_{slot}_'
        if sample.get(p+'allocated')!=1 or sample.get(p+'allocated_start')!=1 or sample.get(p+'pool_id')!=slot:continue
        kind,callback=sample.get(p+'type'),sample.get(p+'behavior_handler')
        if kind!=sample.get(p+'type_start') or callback!=sample.get(p+'behavior_handler_start'):continue
        if any(d['callback']==callback and kind in d['types'] for d in DEFINITIONS.values()):
            owners[ACTOR_START+slot*STRIDE]=(slot,kind,callback)
    if not owners:return []
    fields=[]
    for i in range(RECORDS):
        address=POOL+i*0x40
        fields.extend([(f'o{i}',2,address+8,'I'),(f'd{i}',2,address+0x14,'I'),(f's{i}',2,address+0xC,'I')])
    metadata=pine.snapshot(fields)
    results=[]
    for i in range(RECORDS):
        if len(results)>=LIMIT:break
        owner,definition,state=(metadata[k+str(i)] for k in ('o','d','s'))
        d=DEFINITIONS.get(definition)
        if owner not in owners or not d or not state&0xFF:continue
        slot,kind,callback=owners[owner]
        if callback!=d['callback'] or kind not in d['types']:continue
        address=POOL+i*0x40
        row=dict(slot=slot,actor=hex(owner),record=hex(address),definition_id=d['id'],
                 node=d['node'],radius_candidate=d['radius'],damage_active=None,
                 confidence='UNVERIFIED primitive/anatomy/damage activation')
        results.append(row)
        before=pine.snapshot([('model',2,owner+0x34,'I')])
        model=before['model']
        if not pointer(model,0x820+4*(d['node']+1)):
            row['state']='Invalid model pointer';continue
        node_address=model+0x820+4*d['node']
        matrix_pointer=pine.snapshot([('matrix',2,node_address,'I')])['matrix']
        if not pointer(matrix_pointer,64):
            row['state']='Invalid transform pointer';continue
        last=pine.snapshot([(f'm{j}',2,matrix_pointer+4*j,'f') for j in range(16)]+[
            ('owner',2,address+8,'I'),('definition',2,address+0x14,'I'),('state',2,address+0xC,'I'),
            ('model',2,owner+0x34,'I'),('matrix',2,node_address,'I'),
            ('allocated',0,owner,'B'),('kind',0,owner+3,'B'),('callback',2,owner+0x14,'I'),
            ('action_start',2,owner+8,'I'),('gate',0,owner+0x115,'B'),
            ('prev_x',2,address+0x30,'f'),('prev_y',2,address+0x34,'f'),('prev_z',2,address+0x38,'f'),
            ('previous_valid',0,address+0x2B,'B'),('action_end',2,owner+8,'I')])
        stable=(last['owner']==owner and last['definition']==definition and last['model']==model
                and last['matrix']==matrix_pointer and last['allocated']==1 and last['kind']==kind
                and last['callback']==callback and last['state']==state
                and last['action_start']==last['action_end'])
        word=last['state'];active,delay,lifetime=word&255,(word>>16)&255,(word>>24)&255
        matrix=[last[f'm{j}'] for j in range(16)]
        action=last['action_end']
        row.update(guards_stable=stable,delay=delay,lifetime=lifetime,gate=last['gate'],
                   category=action&255,action=(action>>8)&255,phase=(action>>16)&255,
                   state=processing_state(active,last['gate'],delay,lifetime) if stable else 'Changing during read',
                   matrix_pointer=hex(matrix_pointer),matrix_f32=matrix,
                   center_xyz=center(matrix,d['local']) if stable else None,
                   previous_center_xyz=[last['prev_x'],last['prev_y'],last['prev_z']],
                   previous_valid=last['previous_valid'])
        if len(results)>=LIMIT:break
    return results
