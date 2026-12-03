"""Conservative runtime item annotations from checked scenario definitions."""
import json
from pathlib import Path

PATH=Path(__file__).resolve().parents[1]/'derived/wild_things_items.json'
try:
    DATA=json.loads(PATH.read_text(encoding='utf-8'))
except (OSError,ValueError):
    DATA={'definitions':[]}
BY_ID={d['item_id']:d for d in DATA['definitions']}
BY_INDEX={d['index']:d for d in DATA['definitions']}


def world_item_visible(room_id, rooms, appearance, a, b, contains):
    if not room_id or room_id not in rooms or not contains(rooms[room_id],a,b):return False
    prefixes=set()
    if room_id.startswith('040'):
        identities={r['placement_id'] for distribution in DATA.get('distributions',{}).values()
                    for r in distribution.get('rows',[]) if r.get('item_id')==appearance and not r.get('absent_candidate')}
        for placement in DATA.get('placements',[]):
            if placement['placement_id'] not in identities:continue
            for position in (placement['position'],placement.get('alternate_position')):
                if position and abs(position[0]-a)<=2 and abs(position[2]-b)<=2:
                    prefixes.add(placement['candidate_room_prefix'])
    if not prefixes:
        prefixes={rid[:5] for rid,room in rooms.items() if contains(room,a,b)}
    return prefixes=={room_id[:5]}


def offline_names(difficulty):
    """Probable compacted single-player identities, never overwrite valid live IDs."""
    rows=DATA.get('distributions',{}).get(difficulty,{}).get('rows',[])
    return {r['predicted_runtime_entry']:r['name'] for r in rows
            if r.get('predicted_runtime_entry') is not None}


def details(appearance, behavior, scenario, valid):
    unknown=dict(category='Unknown',quantity_kind='Unit unknown',capacity=None,
                 definition_status='Unresolved',definition_index=None,change=None)
    if not valid or scenario!=40:return unknown
    definition=BY_ID.get(appearance)
    if not definition:return unknown
    if behavior is not None and BY_INDEX.get(behavior,{}).get('item_id')!=appearance:
        return dict(unknown,definition_status='Appearance/behavior conflict; semantics withheld')
    flags,subtype=definition['category_flags'],definition['subtype_raw']
    if flags&2:kind='Ammo stack (probable)'
    elif subtype in (4,8):kind='Magazine rounds (probable)'
    elif flags&1 and subtype in (32,64):kind='Loaded rounds (probable)'
    elif flags&1 and subtype==16 and definition['change_flags_raw']&8:
        kind='Durability (probable)'
    elif flags&4:kind='Recovery uses (probable)'
    else:kind='Uses / count; exact unit unknown'
    change=None
    if definition['change_flags_raw']&8:
        target=definition['transform_item_id_raw']
        change='Change target (probable): '+BY_ID.get(target,{}).get('name',f'{target:04X}')
    return dict(category=definition['category']+' (probable)',quantity_kind=kind,
                capacity=definition['capacity_raw'],definition_index=definition['index'],
                definition_status='Appearance/behavior match (probable)' if behavior is not None
                                  else 'Appearance match only (probable)',change=change)


def state(item):
    if not item.get('valid'):return 'Invalid / changing'
    value=item.get('collected')
    if value==0:return 'World candidate'
    if value is None:return 'Unknown'
    return f'Pickup/state flag {value}; ownership unresolved'


def personal_identity(appearance, scenario, valid):
    """Association only; a guide cannot identify the current holder or runtime entry."""
    if not valid or not isinstance(appearance,int) or not 0<=appearance<=65535:
        return None,None
    owner=None
    if scenario in (20,40):
        definition=BY_ID.get(appearance,{})
        code=definition.get('personal_character_raw',0)
        if 1<=code<=8:
            owner=('Kevin','Mark','Jim','George','David','Alyssa','Yoko','Cindy')[code-1]+' [prob.]'
    return f'0x{appearance:04X}',owner


def static_placements(room_id, difficulty):
    """Expected single-player placements, not observations of spawned/remaining items."""
    if not room_id or not room_id.startswith('040'):return []
    rows={r['placement_id']:r for r in DATA.get('distributions',{}).get(difficulty,{}).get('rows',[])}
    out=[]
    for placement in DATA.get('placements',[]):
        if placement['candidate_room_prefix']!=room_id[:5]:continue
        row=rows.get(placement['placement_id'])
        if not row or row['absent_candidate']:continue
        out.append(dict(placement_id=placement['placement_id'],item_id=f"0x{row['item_id']:04X}",
            name=row['name'],expected_quantity=row['quantity'],position=placement['position'],
            alternate_position=placement['alternate_position'],
            predicted_runtime_entry=row['predicted_runtime_entry'],
            status='Static candidate; spawned/remaining state unverified; room variant unresolved'))
    return out
