"""Reproduce checked family tables with bounded reads; preserve semantic uncertainty."""
import json
import struct
from audit_zombie_actions import Module, ROOT
from enemy_action_proposals import proposal_fields



CHECKED = {
    0x625910: (0x76A690, 6, {1:(0x76A6B0,9),2:(0x76A6E0,4),
        3:(0x76A6F0,5),4:(0x76A710,6),5:(0x76A730,5)}),
    0x61F210: (0x76A4E0, 6, {1:(0x76A500,19),2:(0x76A550,8),
        3:(0x76A570,2),4:(0x76A578,1),5:(0x76A580,7)}),
    0x6EA6D0: (0x78AE90, 9, {1:(0x78AEC0,9),2:(0x78AEF0,9),
        5:(0x78AEE8,1),6:(0x78AF38,2)}),
}
SEMANTICS = {0:'Initialization',1:'Normal behavior',2:'Attack-associated sequence',
             3:'Damage reaction',4:'Lifecycle sequence',5:'Scripted / special behavior'}


def build():
    inventory=json.loads((ROOT/'derived/enemy_family_dispatch.json').read_text())
    module=Module(ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    families=[]
    try:
        for handler,(main,count,tables) in CHECKED.items():
            pointers=struct.unpack('<'+str(count)+'I',module.read(main,count*4))
            entries=[]
            for category,(table,n) in tables.items():
                words=struct.unpack('<'+str(n)+'I',module.read(table,n*4))
                for action,pointer in enumerate(words):
                    if not module.base<=pointer<module.base+module.code_size:
                        raise ValueError('Non-code pointer in checked table')
                    entries.append(dict(category=category,action=action,handler=hex(pointer),
                        table_address=hex(table+action*4),structure_confidence='CONFIRMED',
                        interpretation=SEMANTICS.get(category,'Special behavior'),
                        semantic_confidence='UNKNOWN' if category==6 else 'PROBABLE',pose=None,phase_meanings=None,
                        aliases=[i for i,p in enumerate(words) if p==pointer],
                        **proposal_fields(handler,category,action)))
            families.append(dict(handler=hex(handler),main_table=hex(main),
                category_handlers=[hex(p) for p in pointers],entries=entries))
        return dict(types=inventory['types'],checked_families=families,
            bytes_read=module.bytes_read,coverage='Dispatch inventory: 104 remap storage slots / 43 callbacks. '
                'Checked subaction tables: canine, elephant, lion. Human zombie audit separate. '
                'Other discovered tables are syntactic candidates, not decoded poses.',
            limitations=['Table coverage does not establish legal/reachable IDs.',
                'Attack-associated sequences include preparation, follow-through and recovery.',
                'Do not apply human-zombie grab/removal meanings to other families.',
                'Shared callback does not prove equal abilities or damage for all variants.',
                'Exact visible moves and most phases require synchronized verification.'])
    finally:module.stream.close()


if __name__=='__main__':
    result=build()
    (ROOT/'derived/enemy_actions.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Checked entries:',sum(len(f['entries']) for f in result['checked_families']))
    print('Bytes read:',result['bytes_read'])
