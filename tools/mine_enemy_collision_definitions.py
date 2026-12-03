"""Reproduce three targeted enemy collision definitions; game files read only.

This is a static structural extraction, not verified attack/body-part labels.
Only explicit descriptors, shapes and phase-table slices are read.
"""
import json
import struct
from audit_zombie_actions import Module, ROOT


def mine():
    module=Module(ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    entries=[]
    try:
        for index,association in [(0x53,'Zombie 2/10 initialization'),
                                  (0x93,'Zombie 7/4 phase 11 initialization'),
                                  (8,'Canine 2/2 initialization')]:
            address=0x76FAB0+index*32
            raw=module.read(address,32)
            dispatch=0x772180+raw[14]*8
            shape_type,shape_pointer=struct.unpack('<2I',module.read(dispatch,8))
            if shape_type!=2:
                raise ValueError('Expected checked type-2 definition')
            shape=module.read(shape_pointer,16)
            entries.append(dict(definition_id=index,association=association,
                definition_address=hex(address),definition_hex=raw.hex(' '),
                initial_delay_counter=raw[0],initial_lifetime_counter=raw[1],
                lifetime_255_is_sentinel=True,dispatch_address=hex(dispatch),
                shape_type=shape_type,shape_address=hex(shape_pointer),shape_hex=shape.hex(' '),
                local_center_xyz=list(struct.unpack('<3f',shape[:12])),
                radius_candidate=struct.unpack_from('<H',shape,12)[0],
                transform_index=struct.unpack_from('<H',shape,14)[0],
                structure_confidence='CONFIRMED',
                primitive_confidence='PROBABLE sphere/swept sphere; live verification pending',
                anatomical_identity=None,damage_active=None))
        phase_tables={name:[hex(v) for v in struct.unpack('<'+'I'*count,module.read(address,count*4))]
                      for name,address,count in [('zombie_2_10',0x775258,4),
                                                 ('zombie_7_4',0x7753D0,14)]}
        return dict(entries=entries,phase_tables=phase_tables,bytes_read=module.bytes_read,
                    transform_chain='*(actor+0x34) -> *(model+0x820+4*index) -> matrix',
                    center_formula='translation + localX*basisX + localY*basisY + localZ*basisZ',
                    activation='Registration != damage active. Actor+0x115 bit0 removes registration; bit1 skips processing. Record+0x0E delays, +0x0F expires (255 sentinel). Counters are update steps, not seconds.',
                    limits='Only these definitions; ordinary grab eligibility, body collision and hurtboxes remain separate and unresolved.')
    finally:
        module.stream.close()


if __name__=='__main__':
    output=ROOT/'derived/enemy_collision_definitions.json'
    output.write_text(json.dumps(mine(),indent=2)+'\n',encoding='utf-8')
    print(output)
