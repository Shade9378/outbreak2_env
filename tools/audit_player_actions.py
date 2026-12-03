"""Bounded human-action dispatch audit. No emulator/game mutations.

Main controller: BIN/2.dat 0x691A90; tables traced at 0x691C44 and 0x691D74.
Pointer-run coverage is storage evidence, not legal/reachable action-ID limits.
"""
import argparse
import json
import struct
import sys
from audit_zombie_actions import Module,ROOT
from inspect_enemy_span import decode
from player_action_labels import interpretation

TABLES={1:(0x76E160,226),2:(0x76E550,55),5:(0x76CF60,23)}


def audit(dependency_path):
    sys.path.insert(0,dependency_path)
    from capstone import Cs,CS_ARCH_MIPS,CS_MODE_MIPS64,CS_MODE_LITTLE_ENDIAN
    decoder=Cs(CS_ARCH_MIPS,CS_MODE_MIPS64|CS_MODE_LITTLE_ENDIAN)
    m=Module(ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    try:
        mains={hex(a):[hex(p) if p else None for p in struct.unpack('<16I',m.read(a,64))]
               for a in (0x76E0E0,0x76E120)}
        entries=[];handlers={};assembly=[]
        for category,(table,count) in TABLES.items():
            pointers=struct.unpack('<'+str(count)+'I',m.read(table,count*4))
            for action,pc in enumerate(pointers):
                if not m.base<=pc<m.base+m.code_size:raise ValueError('Non-code pointer in covered table')
                entries.append(dict(category=category,action=action,handler=hex(pc),
                    table_address=hex(table+action*4),structure_confidence='CONFIRMED',
                    interpretation=None,semantic_confidence='UNKNOWN',
                    phase_meanings=None,aliases=[i for i,p in enumerate(pointers) if p==pc]))
                if hex(pc) not in handlers:
                    raw=m.read(pc,192);lines=decode(raw,pc,decoder)
                    handlers[hex(pc)]=dict(prefix_bytes=192,boundary_is_candidate=True,
                        lines=lines,calls=[l for l in lines if 'jal ' in l],
                        phase_reads=[l for l in lines if 'lbu ' in l and '0xa(' in l])
                    assembly.append('\n'.join(['\nHANDLER '+hex(pc)]+lines))
        return dict(controller='0x691A90',main_tables=mains,entries=entries,handlers=handlers,
            bytes_read=m.bytes_read,coverage='Normal/attack-associated/paired-reaction pointer runs only. '
                'Other main-category routines and input-processing tables are distinct; not all poses decoded.',
            limitations=['Pointer-run bounds do not establish legal/reachable IDs.',
                'Prefix reads may include adjacent functions; no semantic auto-promotion.',
                'Character, weapon, phase and reaction mode can change the visible pose.',
                'No synchronized live validation in this audit.']),'\n'.join(assembly)
    finally:m.stream.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-path',default='C:/Users/irona/AppData/Local/Temp/pcsx_rl_disasm_deps')
    args=parser.parse_args();data,assembly=audit(args.dependency_path)
    for entry in data['entries']:
        label,confidence=interpretation(entry['category'],entry['action'],entry['handler'])
        entry['interpretation']=label
        entry['semantic_confidence']=confidence
    (ROOT/'derived/player_action_dispatch.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    (ROOT/'derived/player_action_dispatch.asm.txt').write_text(assembly,encoding='utf-8')
    print(len(data['entries']),'entries;',len(data['handlers']),'unique prefixes;',data['bytes_read'],'bytes read')
