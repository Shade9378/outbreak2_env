"""Prepare a candidate reset config from bounded reads of an existing save.

Never loads PCSX2 or writes the save. The candidate start still needs review.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct
import zipfile


def memory_stream(archive,path,info,stack):
    if info.compress_type!=93:return stack.enter_context(archive.open(info))
    import zstandard
    raw=stack.enter_context(Path(path).open('rb'));raw.seek(info.header_offset)
    header=raw.read(30)
    if header[:4]!=b'PK\x03\x04' or info.flag_bits&1:raise ValueError('Unsupported local ZIP header')
    names,extra=struct.unpack_from('<HH',header,26);raw.seek(names+extra,1)
    class Limited:
        remaining=info.compress_size
        def read(self,size=-1):
            n=min(self.remaining,size if size>=0 else self.remaining);self.remaining-=n
            return raw.read(n)
    reader=zstandard.ZstdDecompressor(max_window_size=32*1024*1024).stream_reader(Limited())
    return stack.enter_context(reader)


def prepare(state_file,output,slot=10,mode='tank',preview=None):
    state_file,output=Path(state_file),Path(output)
    fields={'health':(0x4C6350,'H'),'position_a':(0x4C5E48,'f'),'position_b':(0x4C5E50,'f'),
            'resource_scenario':(0x30095A,'H'),'resource_room':(0x30095C,'H'),
            'resource_variant':(0x30095E,'H'),'character':(0x4C69C0,'B'),
            'inventory_0':(0x4C6AA4,'B'),'player_allocated':(0x4C5E10,'B'),
            'success_raw':(0x3D4EF6,'B')}
    values={}
    with zipfile.ZipFile(state_file) as archive:
        info=archive.getinfo('eeMemory.bin')
        if info.file_size!=0x2000000:raise ValueError('Expected 32MiB EE RAM save member')
        with ExitStack() as stack:
            stream=memory_stream(archive,state_file,info,stack)
            position=0
            for name,(address,fmt) in sorted(fields.items(),key=lambda x:x[1][0]):
                stream.read(address-position);size=struct.calcsize(fmt)
                values[name]=struct.unpack('<'+fmt,stream.read(size))[0];position=address+size
        if preview and 'Screenshot.png' in archive.namelist():Path(preview).write_bytes(archive.read('Screenshot.png'))
    if values['resource_scenario']!=40 or not values['player_allocated'] or values['success_raw']:
        raise ValueError('Save is not a recognizable unfinished Wild Things player state; do not assume a valid reset')
    config=json.loads(Path('data/env_config.v2.example.json').read_text(encoding='utf-8'))
    config.update(action_mode=mode)
    config['reset'].update(slot=slot,state_file=str(state_file.resolve()),
        expected={name:dict(value=value,tolerance=1.0 if name.startswith('position') else 0)
                  for name,value in values.items() if name not in ('success_raw','player_allocated')})
    config['reset']['candidate_status']='Existing save inspected offline; intended start and live load still unverified'
    config['reset']['state_sha256']=hashlib.sha256(state_file.read_bytes()).hexdigest()
    with output.open('x',encoding='utf-8') as f:f.write(json.dumps(config,indent=2)+'\n')
    return dict(anchor_values=values,ee_prefix_bytes_decompressed=position,config=str(output),
                state_modified=False,live_load_performed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state-file',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('data/env_config.local.json'));p.add_argument('--slot',type=int,choices=range(1,11),default=10)
    p.add_argument('--mode',choices=['tank','modern'],default='tank');p.add_argument('--preview',type=Path)
    a=p.parse_args();print(json.dumps(prepare(a.state_file,a.output,a.slot,a.mode,a.preview),indent=2))
