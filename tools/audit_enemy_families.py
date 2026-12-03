"""Bounded all-family dispatch inventory; semantics require separate evidence.

Type remap and handler tables were traced through spawn code 0x6E892C–48.
No emulator operations, payload extraction or game-file writes.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
from audit_zombie_actions import Module,ROOT
from inspect_enemy_span import decode


def table_candidates(raw,pc,module):
    """Syntactic dispatch candidates near loads of category +8 or action +9.

Not a full MIPS dataflow analysis: retained confidence is CANDIDATE until checked.
"""
    words=struct.unpack('<'+'I'*(len(raw)//4),raw);result=[]
    for i,w in enumerate(words):
        if w>>26!=0x24 or w&65535 not in (8,9):continue
        field=w&65535
        for j in range(max(0,i-8),min(i+14,len(words))):
            upper=words[j]
            if upper>>26!=15:continue
            reg=upper>>16&31
            for k in range(j+1,min(j+8,len(words))):
                lower=words[k]
                if lower>>26!=9 or lower>>21&31!=reg:continue
                imm=lower&65535;imm=imm if imm<32768 else imm-65536
                address=((upper&65535)<<16)+imm
                if not module.base+module.code_size<=address<module.base+module.code_size+module.data_size:continue

                size=min(128,module.base+module.code_size+module.data_size-address)
                data=module.read(address,size);pointers=[]
                for value in struct.unpack('<'+'I'*(len(data)//4),data[:len(data)//4*4]):
                    if not module.base<=value<module.base+module.code_size:break
                    pointers.append(value)
                if pointers and any(v>>26==0 and (v&63) in (8,9) and (v>>21&31)!=31
                                    for v in words[k+1:min(i+21,len(words))]):
                    row=dict(load_pc=hex(pc+i*4),field_offset=hex(field),table=hex(address),
                        pointers=[hex(p) for p in pointers],confidence='CANDIDATE',
                        storage_count_is_lower_bound=True)
                    if not any(r['field_offset']==row['field_offset'] and r['table']==row['table'] for r in result):
                        result.append(row)
    return result


def audit(prefix_size=1024):
    from capstone import Cs,CS_ARCH_MIPS,CS_MODE_MIPS64,CS_MODE_LITTLE_ENDIAN
    d=Cs(CS_ARCH_MIPS,CS_MODE_MIPS64|CS_MODE_LITTLE_ENDIAN)
    m=Module(ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    try:
        remap=struct.unpack('<104h',m.read(0x766EE0,208))
        pointers=struct.unpack('<47I',m.read(0x766FB0,188))
        types=[];families=[];assembly=[]
        for kind,index in enumerate(remap):
            if not 0<=index<len(pointers):raise ValueError('Invalid remap')
            types.append(dict(type=kind,type_hex=hex(kind),handler_index=index,handler=hex(pointers[index]),
                mapping_confidence='CONFIRMED',default_handler=index==0))
        for pc in sorted(set(pointers)):
            raw=m.read(pc,prefix_size);lines=decode(raw,pc,d)
            members=[t['type'] for t in types if t['handler']==hex(pc)]
            candidates=table_candidates(raw,pc,m)
            families.append(dict(handler=hex(pc),types=members,prefix_bytes=prefix_size,
                dispatch_candidates=candidates,semantic_confidence='UNKNOWN'))
            assembly.append('\n'.join([f'\nHANDLER {hex(pc)} types {members}']+lines))


        prefixes={}
        for family in families:
            mains=[c for c in family['dispatch_candidates'] if c['field_offset']=='0x8']
            subtables=[]
            for main in mains:
                for p in main['pointers']:
                    pc=int(p,16)
                    if pc not in prefixes:
                        raw=m.read(pc,512);prefixes[pc]=(raw,decode(raw,pc,d))
                        assembly.append('\n'.join([f'\nWRAPPER {p}']+prefixes[pc][1]))
                    for row in table_candidates(prefixes[pc][0],pc,m):
                        if row['field_offset']=='0x9':
                            row=dict(row,wrapper=p)
                            if not any(x['table']==row['table'] and x['wrapper']==p for x in subtables):subtables.append(row)
            family['subaction_candidates']=subtables
            for sub in subtables:
                start=int(sub['table'],16)
                boundary=min([int(s['table'],16) for s in subtables
                    if start<int(s['table'],16)<start+len(sub['pointers'])*4] or [start+len(sub['pointers'])*4])
                sub['pointers']=sub['pointers'][:(boundary-start)//4]
            for main in mains:
                start=int(main['table'],16)
                boundary=min([int(s['table'],16) for s in subtables
                    if start<int(s['table'],16)<=start+len(main['pointers'])*4] or [start+len(main['pointers'])*4])
                main['pointers']=main['pointers'][:(boundary-start)//4]
            family['category_candidates']=[dict(category=i,handler=p,table=c['table'])
                for c in mains for i,p in enumerate(c['pointers'])]
            if family['handler']=='0x6c69d0':

                for c in mains:c['pointers']=c['pointers'][:12]
                family['category_candidates']=family['category_candidates'][:12]
        return dict(remap_table='0x766EE0',handler_table='0x766FB0',
            types=types,families=families,bytes_read=m.bytes_read,
            limits='104 remap storage entries, not all 256 u8 values. Default mapping is not proof of unused type. '
                   'Prefix-only syntactic candidates may miss dispatches or include neighboring functions; '
                   'pointer runs are not exact category counts. No visual action semantics inferred.'),'\n'.join(assembly)
    finally:m.stream.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-path',default='C:/Users/irona/AppData/Local/Temp/pcsx_rl_disasm_deps')
    args=p.parse_args();sys.path.insert(0,args.dependency_path)
    result,assembly=audit()
    (ROOT/'derived/enemy_family_dispatch.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (ROOT/'derived/enemy_family_dispatch.asm.txt').write_text(assembly,encoding='utf-8')
    for f in result['families']:
        print(f['handler'],'types',','.join(hex(t) for t in f['types']),
              'tables',[(c['field_offset'],c['table'],len(c['pointers'])) for c in f['dispatch_candidates']])
    print('bytes_read',result['bytes_read'])
