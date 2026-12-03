"""Read-only, bounded type/variant descriptor and ELF model-name lookup.

Only selected types are inspected. Resource names are candidates, not proof of
behavior, runtime reachability, or compatibility of other resource banks.
"""
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / 'game_iso/Resident Evil - Outbreak - File 2 (USA)'
SELECTED = (1,2,0x11,0x1F,0x20,0x25,0x41)


def mine(selected=SELECTED):
    with (GAME/'BIN/0.dat').open('rb') as module, (GAME/'SLUS_209.84').open('rb') as elf:
        header=module.read(64)
        if header[:4]!=b'MWo3': raise ValueError('Expected MWo3')
        base=struct.unpack_from('<I',header,8)[0]
        module_size=(GAME/'BIN/0.dat').stat().st_size
        elf_header=elf.read(52)
        if elf_header[:6]!=b'\x7fELF\x01\x01': raise ValueError('Expected ELF32 little-endian')
        phoff=struct.unpack_from('<I',elf_header,28)[0]
        entsize,count=struct.unpack_from('<HH',elf_header,42)
        segments=[]
        for i in range(count):
            elf.seek(phoff+i*entsize)
            segments.append(struct.unpack('<8I',elf.read(32)))
        def mr(address,size):
            offset=address-base
            if offset<0 or offset+size>module_size: raise ValueError('Out-of-module read')
            module.seek(offset);raw=module.read(size)
            if len(raw)!=size: raise ValueError('Short module read')
            return raw
        def er(address,size):
            for kind,offset,vaddr,_,filesize,_,_,_ in segments:
                if kind==1 and vaddr<=address and address+size<=vaddr+filesize:
                    elf.seek(offset+address-vaddr);raw=elf.read(size)
                    if len(raw)!=size: raise ValueError('Short ELF read')
                    return raw
            raise ValueError('Unmapped ELF address')
        cache={}
        def model_name(resource):
            if resource not in cache:
                try:
                    pointer=struct.unpack('<I',er(0x21A9D0+resource*4,4))[0]
                    raw=er(pointer,64)
                    if b'\0' not in raw: raise ValueError('Unterminated bounded name')
                    name=raw.split(b'\0',1)[0].decode('ascii')
                    if not name.startswith('DATA\\ROM\\MODEL\\'): raise ValueError('Not a model path')
                    cache[resource]=name
                except (ValueError,UnicodeError): cache[resource]=None
            return cache[resource]
        rows=[]
        for kind in selected:
            pointer,count=struct.unpack('<II',mr(0x3A2360+kind*8,8))
            if not 0<count<=128: raise ValueError('Unexpected descriptor count')
            data=mr(pointer,count*16);variants=[]
            for index in range(count):
                raw=data[index*16:index*16+16]
                variants.append(dict(variant=index,descriptor_address=hex(pointer+index*16),
                    raw_hex=raw.hex(),model_resource_id=raw[0],
                    model_path=model_name(raw[0]),scale_f32=struct.unpack_from('<f',raw,8)[0],
                    scale_meaning_confidence='PROBABLE; vector initialization confirmed, not movement speed',
                    identical_descriptor_variants=[j for j in range(count)
                        if data[j*16:j*16+16]==raw]))
            rows.append(dict(type=kind,type_hex=hex(kind),descriptor_pointer=hex(pointer),
                descriptor_count=count,variants=variants))
        return dict(type_directory='0x3A2360',filename_table='0x21A9D0',
            address_convention='Legacy base is actual creature structure minus 0x40',
            scale_evidence='BIN/2.dat 0x6E7D18–0x6E7D24 copies descriptor f32 +8 to actual +0xB4/+0xB8/+0xBC',
            limitations=['Only selected types inspected; counts do not establish live reachability.',
                'Model names identify resources, not health, speed, AI or action support.',
                'Null model_path means this filename-table path could not resolve it; never guess a species.',
                'Web model identities are separately documented; no online names fabricated in parser.'],types=rows)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-resource-types',action='store_true',help='Read known resource directory types 0..0x41')
    args=parser.parse_args()
    result=mine(tuple(range(0x42)) if args.all_resource_types else SELECTED)
    output=ROOT/'derived'/('all_enemy_type_resources.json' if args.all_resource_types else 'enemy_type_catalog.json')
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for row in result['types']:
        models={v['model_path'] for v in row['variants'] if v['model_path']}
        print(row['type_hex'],row['descriptor_count'],'descriptors;',len(models),'model paths')
        if row['type']==1:
            for v in row['variants']:
                if v['variant'] in (0,2,5,8,10,16,19,31,32,90,94,99):
                    print(' ',v['variant'],v['model_path'],v['scale_f32'])
