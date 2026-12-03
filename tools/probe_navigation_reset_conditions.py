"""Bounded private-instance probe of physical actor and pooled-pickup suppression."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import time
import numpy as np
import psutil
import torch
from src.environment.pcsx2_backend import Field
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def survey(client):
    fields=[]
    for slot in range(50):
        base=0x44DE90+slot*0xDB0
        for name,offset,kind in [('allocated',0,'u8'),('type',3,'u8'),('slot',6,'u8'),
                ('handler',0x14,'u32'),('health',0x540,'i16'),('collision',0x115,'u8'),('flags',0xCB0,'u32')]:
            fields.append(Field(f'e{slot}_{name}',base+offset,kind))
    for slot in range(1,256):
        base=0x3E1C60+(slot-1)*0x3C
        for name,offset,kind in [('allocated',-4,'u8'),('entry',0,'u8'),('appearance',2,'u16'),('collected',0x24,'u8')]:
            fields.append(Field(f'i{slot}_{name}',base+offset,kind))
    fields.extend([Field('hp',0x4C6350,'u16'),Field('joseph_event_word',0x3D4EFC,'u32')])
    return client.read(fields)


def write(client,address,value,kind):
    op,fmt={'u8':(4,'B'),'u32':(6,'I')}[kind]
    if client._request(struct.pack('<BI'+fmt,op,address,value)):raise RuntimeError('Unexpected write reply')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--integrated',action='store_true');a=p.parse_args()
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    hashes={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_save','source_settings')}
    process=env=None;result=dict(status='running',cycles=[],training=False)
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,1))
        config=json.loads(Path(manifest['environment_config']).read_text())
        saved=torch.load('derived/training/v4_continuation_20261128/training/last.pt',map_location='cpu',weights_only=True)
        for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback'):
            config[key]=copy.deepcopy(saved['configuration']['environment'][key])
        config.pop('learning_objective',None)
        if a.integrated:config['navigation_setup']=dict(version='private_navigation_ablation_v1')
        env=make_factory(config,action_set='semantic')();client=env.unwrapped.backend.client
        def active(fn):
            guard.check();env.clock.resume()
            try:return fn()
            finally:env.clock.freeze()
        for cycle in range(3):
            _,reset_info=env.reset();owned=config['owned_process'];proc=psutil.Process(process.pid)
            if abs(proc.create_time()-owned['created'])>.01 or Path(proc.exe()).resolve()!=Path(owned['executable']).resolve():
                raise RuntimeError('Owned process identity mismatch')
            if active(client.game_id)!='SLUS-20984':raise RuntimeError('Wrong game')
            if a.integrated:
                event=reset_info['diagnostics']['navigation_setup']
                for _ in range(75):env.step(np.int64(0))
                after=active(lambda:survey(client))
                remaining=[slot for slot in range(50) if after[f'e{slot}_allocated']]
                world=[slot for slot in range(1,256) if after[f'i{slot}_allocated'] and after[f'i{slot}_entry']==slot and after[f'i{slot}_collected']==0]
                if remaining or world or after['hp']!=2000 or event['reset_generation']!=cycle+1:
                    raise RuntimeError('Integrated reset condition failed')
                row=dict(cycle=cycle,actors_after=remaining,world_items_after=world,health=after['hp'],setup=event)
                result['cycles'].append(row);print(json.dumps(row),flush=True)
                continue
            before=active(lambda:survey(client))
            actors=[slot for slot in range(50) if before[f'e{slot}_allocated']]
            if any(before[f'e{slot}_type']!=1 or before[f'e{slot}_handler']!=0x6C69D0 or before[f'e{slot}_slot']!=slot for slot in actors):
                raise RuntimeError('Probe only supports verified human-zombie actors')
            items=[slot for slot in range(1,256) if before[f'i{slot}_allocated'] and before[f'i{slot}_entry']==slot and before[f'i{slot}_collected']==0]
            def suppress():
                for slot in actors:
                    base=0x44DE90+slot*0xDB0
                    write(client,base+0x115,before[f'e{slot}_collision']|1,'u8')
                    write(client,base+0xCB0,before[f'e{slot}_flags']|0x209,'u32')
                for slot in items:write(client,0x3E1C60+(slot-1)*0x3C+0x24,1,'u8')
            active(suppress)
            for _ in range(3):env.step(np.int64(0))
            active(lambda:[write(client,0x44DE90+slot*0xDB0,0,'u8') for slot in actors])
            for _ in range(75):
                env.step(np.int64(0))
                if Path('STOP_POLICY').exists():raise KeyboardInterrupt()
            after=active(lambda:survey(client))
            remaining=[slot for slot in range(50) if after[f'e{slot}_allocated']]
            world=[slot for slot in range(1,256) if after[f'i{slot}_allocated'] and after[f'i{slot}_entry']==slot and after[f'i{slot}_collected']==0]
            row=dict(cycle=cycle,actors_before=actors,world_items_before=len(items),actors_after=remaining,
                world_items_after=world,hp_before=before['hp'],hp_after=after['hp'],
                event_word_unchanged=before['joseph_event_word']==after['joseph_event_word'])
            result['cycles'].append(row);print(json.dumps(row),flush=True)
            if remaining or world or after['hp']!=before['hp']:raise RuntimeError('Suppression verification failed')
        result['status']='probe_passed_not_full_file_suppression'
        result['limitation']='Scripted readable documents are outside the pooled-pickup table and not yet disabled or verified'
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if env is not None:env.close()
        if process is not None:stop_instance(process)
        result['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value for key,value in hashes.items()}
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
