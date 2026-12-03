"""Cross-check personal-item IDs using cached 020/040 definitions; no game reads."""
import json
from pathlib import Path
import struct

ROOT=Path(__file__).resolve().parents[1]
CHARACTERS=('Kevin','Mark','Jim','George','David','Alyssa','Yoko','Cindy')


def mine():
    wild=json.loads((ROOT/'derived/wild_things_items.json').read_text())
    training=json.loads((ROOT/'derived/r020_scenario.json').read_text())
    comparison={r['raw_u16'][9]:struct.pack('<12H',*r['raw_u16']).hex()
                for r in training['item_metadata']['definitions']}
    entries=[]
    for d in wild['definitions']:
        owner=d['personal_character_raw']
        if not 1<=owner<=8:continue
        entries.append(dict(item_id=d['item_id'],item_id_hex=f"0x{d['item_id']:04X}",
            name=d['name'],character=CHARACTERS[owner-1],descriptor_character_raw=owner,
            player_character_raw=owner-1,definition_index_040=d['index'],
            member_offset_040=d['member_offset'],raw_hex=d['raw_hex'],
            identical_in_020=comparison.get(d['item_id'])==d['raw_hex'],
            identity_confidence='STRONGLY SUPPORTED local IDs/guide association',
            runtime_entry=None,current_holder=None))
    return dict(entries=entries,unassigned_related_ids=[
        dict(item_id=d['item_id'],name=d['name'],descriptor_character_raw=0,
             association='UNKNOWN; do not infer exclusive ownership')
        for d in wild['definitions'] if d['item_id'] in (0x1A2,0x1A3,0x1A4,0x1E)],
        sources=['derived/wild_things_items.json','derived/r020_scenario.json',
            'https://www.projectumbrella.net/biohazard-outbreak-file-2-perfect-capture-guide.html'],
        game_bytes_read=0,limitations=['Item type IDs are not runtime allocation entries.',
            'Two scenarios checked; other scenario copies and NPC substitutions unverified.',
            'Descriptor character context is association, not current inventory ownership.',
            'Personal container layout and lockpick-to-door compatibility remain unresolved.'])


if __name__=='__main__':
    out=mine()
    (ROOT/'derived/personal_items.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(len(out['entries']),'personal IDs;',sum(r['identical_in_020'] for r in out['entries']),'identical in both scenarios')
