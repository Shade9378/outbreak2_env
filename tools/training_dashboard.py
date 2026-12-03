"""Read-only Wild Things training dashboard. Standard library + Tk; offline first."""
import argparse
import json
import math
from pathlib import Path
import queue
import re
import struct
import threading
import time
from datetime import datetime, timezone
import tkinter as tk
from tkinter import ttk

from log_r020_transition import ROOT, ReadOnlyPine
from r020_validation_viewer import floor_height, room_bounds
from enemy_lifecycle import body_removal_state
from zombie_action_labels import ACTION_LABELS, structural_label
from enemy_family_actions import family_action
from enemy_identity import TYPE_NAMES, identity
from player_action_labels import player_action
from player_door_transition import door_transition
from ui_context import ui_context
from mine_completion_ratio import game_completion_ratio
from actor_facing import facing, label as facing_label
from elephant_window_probe import capture as capture_elephant_window, display_segment
from enemy_collision_probe import capture as capture_enemy_collisions
from item_labels import details as item_details, state as item_state, offline_names, personal_identity, static_placements, world_item_visible, BY_INDEX

CHEATS = ROOT / 'documentation/notes/Resident Evil Outbreak File 2 Codes.txt'
CATALOG = ROOT / 'data/labels/dashboard_catalog.json'
MAP = ROOT / 'derived/wild_things_scenario.json'


CREATURE_POOL_START, CREATURE_STRIDE, CREATURE_COUNT = 0x44DE90, 0xDB0, 50
ENEMY_BASES = tuple(CREATURE_POOL_START-0x40+i*CREATURE_STRIDE for i in range(CREATURE_COUNT))
CHARACTERS = ('Kevin', 'Mark', 'Jim', 'George', 'David', 'Alyssa', 'Yoko', 'Cindy')
VIRUS_DENOMINATORS = {entry['id']:entry['denominator'] for entry in
    json.loads((ROOT/'derived/player_virus_denominators.json').read_text(encoding='utf-8'))['characters']}
DIFFICULTIES = ('EASY', 'NORMAL', 'HARD', 'VERY HARD')
ROOM_NAMES = {'0400100':'Elephant Restaurant', '0400200':'Back Alley',
              '0400300':'In front of Elephant Restaurant'}
PLAYER_ANIMATIONS = {}


def compact_cell(value, column, current_action=False):
    """Presentation only; complete row values remain available in the details pane."""
    text = str(fmt(value))
    if current_action:
        if text.startswith('Not decoded'):return 'Not decoded'
        if ': ' in text:
            confidence, description=text.split(': ',1)
            label=description.split(' · ',1)[0].split(';',1)[0]
            label=label.replace('Backward movement','Walking backward')
            label=label.replace('Weapon-use sequence (fire / reload unresolved)','Weapon use')
            label=label.replace('Idle / neutral sequence','Idle / neutral')
            certainty=('obs: Alyssa' if confidence.startswith('USER-OBSERVED Alyssa') else
                       'obs' if confidence.startswith('USER-OBSERVED') else
                       'prob.' if confidence=='PROBABLE' else '?')
            return f'{label} [{certainty}]'
    text=text.replace(' (probable)',' [prob.]')
    if column=='Equipped':text=text.replace('Equipped (entry match)','Equipped')
    limit=48 if column in ('Value','Action','State','Meaning','Source address') else 60
    return text if len(text)<=limit else text[:limit-1]+'…'
DOOR_COLORS = {'Locked':'#ff8c00', 'Unlocked':'#4ade80', 'Open':'#60a5fa',
               'Transition':'#fbbf24', 'Unknown':'#9ca3af'}


def door_color(door):
    """Use the same decoded state shown in the Doors table, with open priority."""
    state=door.get('state')
    if state in ('Open','Transition'):return DOOR_COLORS[state]
    if state=='Closed':return DOOR_COLORS.get(door.get('lock'),DOOR_COLORS['Unknown'])
    return DOOR_COLORS['Unknown']



STATUS_BITS = ((0, 2, 'Bleeding'), (0, 8, 'Downed'), (1, 4, 'Contact'),
    (1, 16, 'Enemy-contact immunity'), (1, 128, 'Target-selection exclusion'),
    (2, 2, 'Normal/control base'), (2, 128, 'Motion active'),
    (3, 4, 'Interaction cancellation'))


def load_catalog(path=CHEATS):
    """Decode labels only; no cheat opcode is executed."""
    if path == CHEATS and CATALOG.is_file():
        catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
        for field in ('appearance', 'behavior'):
            catalog[field] = {int(key): value for key, value in catalog[field].items()}
        catalog['inventory'] = {section: {int(key): value for key, value in entries.items()}
                                for section, entries in catalog['inventory'].items()}
        catalog['events'] = [tuple(event) for event in catalog['events']]
        return catalog
    catalog = {'inventory': {}, 'appearance': {}, 'behavior': {}, 'events': []}
    section = None
    raw = Path(path).read_bytes()
    try: text = raw.decode('utf-8-sig')
    except UnicodeDecodeError: text = raw.decode('cp1252')
    for line in text.splitlines():
        title = line.strip()
        if title.startswith('Item Digits - '):
            section = title
            catalog['inventory'][section] = {}
        elif title == 'Item Appearance Modifier Digits':
            section = 'appearance'
        elif title == 'Item Behavior Modifier Digits':
            section = 'behavior'
        elif title == 'Wild Things Events 1/2':
            section = 'events0'
        elif title == 'Wild Things Events 2/2':
            section = 'events1'
        elif 'Events' in title or title in ('Special Item Digits', 'Character Type Digits',
                                          'Character Model Digits', 'Alternative Costume Digits'):
            section = None
        if section and section.startswith('Item Digits - '):
            match = re.match(r'\s*([0-9a-fA-F]{2})\s*=\s*(.+)', line)
            if match:
                catalog['inventory'][section][int(match[1], 16)] = match[2]
        elif section == 'appearance':
            match = re.match(r'\s*([0-9a-fA-F]{4})\s*=\s*(.+)', line)
            if match:
                catalog['appearance'][int(match[1], 16)] = match[2]
        elif section == 'behavior':
            match = re.match(r'\s*([0-9a-fA-F]{2})\s*-\s*(.+)', line)
            if match:
                catalog['behavior'].setdefault(int(match[1], 16), match[2])
            if title == 'Underbelly':
                section = None
        elif section in ('events0', 'events1'):
            match = re.match(r'^\t([ 1248]{8})\t(.+)', line)
            if match:
                catalog['events'].append((int(section[-1]), int(match[1].replace(' ', '0'), 16), match[2]))
    return catalog


def build_fields(player=1, item_count=125, enemy_bases=ENEMY_BASES, scenario=None):
    if not 1 <= player <= 4 or not 0 <= item_count <= 255 or len(enemy_bases) > 64:
        raise ValueError('Invalid player/item/enemy count')
    delta = (player - 1) * 0x1100
    fields = []
    def add(name, address, fmt):
        op = {'B': 0, 'H': 1, 'h': 1, 'I': 2, 'f': 2}[fmt]
        fields.append((name, op, address, fmt))
    add('tick_start', 0x830D08, 'f')
    add('ui_kind_start',0x7B6CA4,'B');add('ui_active_start',0x4DB3AE,'B')
    add('ui_submenu_start',0x7B6CA2,'B')
    add('difficulty_start', 0x4DB44A, 'B')
    for name, address in [('scenario',0x30095A),('room',0x30095C),('variant',0x30095E)]:
        add('resource_'+name+'_start', address, 'H')
    for name, address in [('player_allocated',0x4C5E10),('action_category',0x4C5E18),
                          ('action_id',0x4C5E19),('action_phase',0x4C5E1A)]:
        add(name+'_start',address+delta,'B')
    add('aim_angle_start',0x4C69F0+delta,'h')
    add('aim_band_start',0x4C69F5+delta,'B')
    add('character_start',0x4C69C0+delta,'B')
    for name,address in [('door_interaction_variant',0x4C68C9),('door_traversal_mode',0x4C68CA)]:
        add(name+'_start',address+delta,'B')
    for name, address, fmt in [('position_a', 0x4C5E48, 'f'), ('position_height',0x4C5E4C,'f'), ('position_b', 0x4C5E50, 'f'),
            ('health', 0x4C6350, 'H'), ('virus', 0x4C69D4, 'I'), ('heading', 0x4C5EA2, 'h'),
            ('character', 0x4C69C0, 'B'), ('ai', 0x4C69C4, 'B'), ('model', 0x4C69D8, 'B'),
            ('action_speed', 0x4C69D0, 'f'), ('movement_scale', 0x4C69E8, 'f'),
            ('equipped', 0x4C6A9C, 'B')]:
        add(name, address + delta, fmt)
    for i in range(4): add(f'status_{i}', 0x4C69C8 + delta + i, 'B')
    for i in range(9): add(f'inventory_{i}', 0x4C6AA4 + delta + i, 'B')


    for name, address, fmt in [('player_allocated',0x4C5E10,'B'),('action_category',0x4C5E18,'B'),
            ('action_id',0x4C5E19,'B'),('action_phase',0x4C5E1A,'B'),
            ('animation_selector',0x4C6330,'H'),('animation_clip',0x4C6002,'H'),
            ('animation_clip_secondary',0x4C6022,'H'),('condition_variant',0x4C69C2,'B'),
            ('paired_pointer_start',0x4C694C,'I'),('paired_mode_start',0x4C635B,'B'),
            ('paired_pointer',0x4C694C,'I'),('paired_mode',0x4C635B,'B')]:
        add(name,address+delta,fmt)
    for i, base in enumerate(enemy_bases):
        add(f'enemy_{i}_allocated_start',base+0x40,'B')
        add(f'enemy_{i}_behavior_handler_start',base+0x54,'I')
        for name, offset, fmt in [('a', 0x78, 'f'), ('height',0x7C,'f'), ('b', 0x80, 'f'), ('heading',0xD2,'h'), ('health', 0x580, 'h'),
                                  ('type_start',0x43,'B'),('variant_start',0xC12,'H'),
                                  ('type', 0x43, 'B'),('variant',0xC12,'H'), ('flags', 0x586, 'H'),
                                  ('action_category_start',0x48,'B'),('action_id_start',0x49,'B'),
                                  ('action_phase_start',0x4A,'B'),('paired_pointer_start',0xB7C,'I'),
                                  ('animation_selector',0x560,'H'),('animation_clip',0x232,'H'),
                                  ('action_category',0x48,'B'),('action_id',0x49,'B'),
                                  ('action_phase',0x4A,'B'),('paired_pointer',0xB7C,'I'),
                                  ('allocated',0x40,'B'),('update_gate',0x41,'B'),('pool_id',0x46,'B'),
                                  ('target_pointer',0x64,'I'),('behavior_handler',0x54,'I')]:
            add(f'enemy_{i}_{name}', base + offset, fmt)
    for entry in range(1, item_count + 1):
        base = 0x3E1C60 + (entry - 1) * 0x3C
        for name,offset,fmt in [('allocated_start',-4,'B'),('entry_start',0,'B'),
                                ('appearance_start',2,'H'),('behavior_start',0x27,'B')]:
            add(f'item_{entry}_{name}',base+offset,fmt)
        for name, offset, fmt in [('entry', 0, 'B'), ('appearance', 2, 'H'), ('a', 4, 'f'),
            ('b', 12, 'f'), ('uses', 0x20, 'H'), ('collected', 0x24, 'B'), ('behavior', 0x27, 'B'), ('allocated',-4,'B')]:
            add(f'item_{entry}_{name}', base + offset, fmt)
    for name, address, fmt in [('events_0', 0x3D4EF8, 'I'), ('events_1', 0x3D4EFC, 'I'),
            ('completion_event_count', 0x3D4F04, 'B'),
            ('clear_flag_raw', 0x3D4EF6, 'B'), ('failure_latch_raw', 0x4DB437, 'B'),
            ('score', 0x3D4EB4, 'I'), ('time_rank', 0x3D4F07, 'B'),
            ('special_count', 0x4DA1F9, 'B'), ('failure_candidate', 0x4DB437, 'B')]: add(name, address, fmt)


    for rid, room in (scenario or {}).get('rooms', {}).items():
        for region in room.get('doors', []):
            binding = door_health_binding(rid, region)
            if binding and not any(f[0] == binding[0] for f in fields):
                add(binding[0], binding[1], 'h')
            state_binding = door_state_binding(rid, region)
            if state_binding:
                door_id, room_id, phase_address, activity_address, lock_address = state_binding
                for name, address, fmt in [(f'door_phase_{door_id}', phase_address, 'B'),
                        (f'door_activity_{door_id}', activity_address, 'B'),
                        (f'door_locks_{room_id}', lock_address, 'H')]:
                    if not any(f[0] == name for f in fields): add(name, address, fmt)
    add('ui_kind',0x7B6CA4,'B');add('ui_active',0x4DB3AE,'B')
    add('ui_submenu',0x7B6CA2,'B')
    add('tick', 0x830D08, 'f')
    add('paired_pointer_end',0x4C694C+delta,'I')
    add('paired_mode_end',0x4C635B+delta,'B')
    add('aim_angle',0x4C69F0+delta,'h')
    add('aim_band',0x4C69F5+delta,'B')
    add('character_end',0x4C69C0+delta,'B')
    for name,address in [('door_interaction_variant',0x4C68C9),('door_traversal_mode',0x4C68CA)]:
        add(name,address+delta,'B')
    add('difficulty_raw', 0x4DB44A, 'B')
    for name, address in [('scenario',0x30095A),('room',0x30095C),('variant',0x30095E)]:
        add('resource_'+name, address, 'H')
    if any(not 0 <= address <= 0x2000000-struct.calcsize(fmt) for _,_,address,fmt in fields):
        raise ValueError('Field outside EE RAM')
    return fields


def finite_position(a, b):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b)


def contains(room, a, b):
    return finite_position(a, b) and any(floor_height(t['vertices'], a, b) is not None
        for t in room['geometry']['ground_candidate']['triangles'])


def resource_id(sample):
    values = tuple(sample.get('resource_'+name) for name in ('scenario','room','variant'))
    if not all(isinstance(value,int) for value in values): return None
    stage, room, variant = values
    if not 0 <= stage <= 999 or not 1 <= room <= 99 or not 0 <= variant <= 99: return None
    start = tuple(sample.get('resource_'+name+'_start') for name in ('scenario','room','variant'))
    if start != values: return None
    return f'{stage:03d}{room:02d}{variant:02d}'


def resolve_room(scenario, sample):
    rid = resource_id(sample)
    if rid is None: return None, 'Room resource changing/loading or selector unavailable', []
    if rid not in scenario['rooms']: return None, f'Live room {rid}; geometry not cached', [rid]
    return rid, 'AUTO · live room-resource selector', [rid]


ZOMBIE_ACTIONS = ACTION_LABELS


def enemy_action(kind, category, action, phase, stable=True, handler=None, handler_stable=True):
    """Recovered human-zombie handler meanings; raw IDs remain visible."""
    if not stable: return 'Changing / unavailable'
    if kind != 1: return family_action(kind,category,action,phase,handler,handler_stable)
    if handler is not None and (not handler_stable or handler != 0x6C69D0):
        return 'Not decoded · alternate/changing behavior callback'
    structural = structural_label(category,action)
    if structural and ('dispatch entry' in structural or category in (0,6,8,9,11)):
        return structural



    if (category,action)==(4,5):
        return {0:'Starting to get up',1:'Getting up'}.get(phase,'Recovery action · phase unresolved')


    if (category,action)==(5,6):
        return {0:'Initializing seated wait',1:'Sitting idle · waiting for activation',
                2:'Sitting idle'}.get(phase,'Seated-wait action · phase unresolved')


    if (category,action,phase)==(3,2,1): return 'Down after damage'
    label = ZOMBIE_ACTIONS.get((category,action))
    if label is None:
        if category == 2: label = 'Attacking · move not yet identified'
        elif category == 3: label = 'Taking damage · reaction not yet identified'
        elif category == 4 and action in range(7,12): label = 'Body removal / respawn'
        else: return structural or 'Not decoded'
    if category == 2 and action in (0,1,2):
        if phase in (1,2): label = 'Starting grab · aligning with target'
        elif phase == 3: label = 'Grabbing / biting'
        elif action in (0,1) and phase in (4,5): label = 'Grabbing · bite transition'
        elif action in (0,1) and phase in (6,7) or action == 2 and phase in (4,5):
            label = 'Releasing grab / recovering'
        else: label = 'Grab / bite sequence · phase unresolved'
        if action == 2: label += ' (prone)'
    return label


def door_health_binding(rid, region):
    """RDT +0x30 -> runtime +0x40 -> room-banked health index (static trace)."""
    door_id = region.get('field_0x30_raw')
    if (not isinstance(rid, str) or len(rid) != 7 or not rid.isdecimal()
            or region.get('kind_raw') not in (0,2) or isinstance(door_id, bool)
            or not isinstance(door_id, int) or not 0 <= door_id < 32): return None
    room_id = int(rid[3:5])
    if not 1 <= room_id <= 99: return None
    return f'door_hp_{room_id}_{door_id}', 0x4C17C0 + room_id*0x40 + door_id*2


def door_state_binding(rid, region):
    """16 current-room runtime slots; persistent room lock bank (BIN/2.dat)."""
    if not door_health_binding(rid, region): return None
    door_id, room_id = region['field_0x30_raw'], int(rid[3:5])
    if door_id >= 16: return None
    return (door_id, room_id, 0x4C3801 + door_id*0x60,
            0x4C3804 + door_id*0x60, 0x4DA300 + room_id*0xC)


def door_states(rid, region, sample):
    binding = door_state_binding(rid, region)
    if not binding: return 'Unknown', 'Unknown', None
    door_id, room_id, phase_address, activity_address, lock_address = binding
    phase, activity = sample.get(f'door_phase_{door_id}'), sample.get(f'door_activity_{door_id}')
    if phase in (0,1,2) and activity in (0,1,2):
        state = 'Transition' if phase == 1 or activity != 0 else {0:'Closed',2:'Open'}[phase]
    else: state = 'Unknown'
    flags = sample.get(f'door_locks_{room_id}')
    lock = ('Locked' if flags & (1 << door_id) else 'Unlocked') if isinstance(flags,int) and 0 <= flags <= 65535 else 'Unknown'
    source = (f'state 0x{phase_address:08X}; motion 0x{activity_address:08X}; '
              f'lock 0x{lock_address:08X} & 0x{1 << door_id:04X}')
    return state, lock, source


def mapped_doors(room, rid, sample):
    """Use the decoded door ID, never the static region enumeration index."""
    regions = room.get('doors', [r for r in room.get('transitions', []) if r.get('kind_raw') == 0])
    doors = []
    for region in regions:
        polygon = region.get('polygon_xz', [])
        if len(polygon) < 3 or not all(finite_position(*point) for point in polygon): continue
        binding = door_health_binding(rid, region)
        door_id = region.get('field_0x30_raw') if binding else None
        state, lock, state_source = door_states(rid, region, sample)
        doors.append(dict(id=f'{rid}:D{door_id}' if binding else f'{rid}:region{region["index"]}', polygon=polygon,
            a=sum(p[0] for p in polygon)/len(polygon), b=sum(p[1] for p in polygon)/len(polygon),
            target=region.get('candidate_target_room', 'unknown'),
            health=sample.get(binding[0]) if binding else None,
            health_slot=f'{binding[1]:#010x}' if binding else None,
            state=state, lock=lock, state_source=state_source,
            binding='room + decoded door ID (static code trace)' if binding else 'door ID not decoded',
            kind_status='door-region candidate; health binding statically traced, not live damage-tested'))
    return doors


def resolve_difficulty(sample, requested='AUTO'):
    if requested != 'AUTO':
        if requested not in DIFFICULTIES: raise ValueError('Invalid difficulty')
        return requested, 'manual override'
    raw = sample.get('difficulty_raw')
    if type(raw) is int and 0 <= raw < 4 and sample.get('difficulty_start') == raw:
        return DIFFICULTIES[raw], 'live @0x004DB44A (static trace)'
    return None, 'unknown / changed during snapshot; no Easy fallback'


def completion_monitor(sample):
    """Dashboard-only presentation; polling freshness remains unverified."""
    words = (sample.get('events_0'), sample.get('events_1'))
    denominator = sample.get('completion_event_count')
    if (not all(isinstance(v, int) and 0 <= v <= 0xffffffff for v in words)
            or not isinstance(denominator, int) or not 1 <= denominator <= 64):
        return 'Completion: Unknown (event data unavailable)'
    completed = sum(v.bit_count() for v in words)
    if completed > denominator:
        return 'Completion: Unknown (inconsistent event data)'
    percentage = game_completion_ratio(*words, denominator)
    return f'Completion: {percentage}% ({completed}/{denominator} events; update timing unverified)'


def model(sample, scenario, catalog, difficulty='AUTO', enemy_bases=ENEMY_BASES,
          previous=None, dt=None, virus_max=None):
    a, b = sample.get('position_a'), sample.get('position_b')
    rid, confidence, matches = resolve_room(scenario, sample)
    room = scenario['rooms'].get(rid)
    difficulty, difficulty_source = resolve_difficulty(sample, difficulty)
    names = (catalog['inventory'].get(f'Item Digits - Wild Things ({difficulty})', {})
             if sample.get('resource_scenario') == 40 else {})
    if sample.get('resource_scenario')==40 and offline_names(difficulty):
        names=offline_names(difficulty)
    items = []
    item_indices = sorted(int(k.split('_')[1]) for k in sample if k.startswith('item_') and k.endswith('_a'))
    for entry in item_indices:
        prefix = f'item_{entry}_'
        appearance = sample.get(prefix+'appearance', -1)
        world_entry_match=sample.get(prefix+'entry')==entry



        stable_held=any(sample.get(f'inventory_{slot}')==entry and
                        sample.get(f'inventory_{slot}_end')==entry for slot in range(9))
        definition=BY_INDEX.get(sample.get(prefix+'behavior'),{})
        held_record=(sample.get(prefix+'entry')==0 and stable_held and
            sample.get('resource_scenario')==40 and definition.get('item_id')==appearance and
            bool(sample.get(prefix+'allocated')) and all(
                sample.get(prefix+n) is not None and sample.get(prefix+n)==sample.get(prefix+n+'_start')
                for n in ('allocated','entry','appearance','behavior')))
        valid=world_entry_match or held_record
        if any(prefix+n+'_start' in sample for n in ('allocated','entry','appearance','behavior')):
            valid = valid and bool(sample.get(prefix+'allocated')) and all(
                sample.get(prefix+n) is not None and sample.get(prefix+n)==sample.get(prefix+n+'_start')
                for n in ('allocated','entry','appearance','behavior'))
        failures=[]
        if not world_entry_match and not held_record:failures.append('record entry mismatch')
        if any(prefix+n+'_start' in sample for n in ('allocated','entry','appearance','behavior')):
            if not sample.get(prefix+'allocated'):failures.append('allocation marker zero/missing')
            for n in ('allocated','entry','appearance','behavior'):
                if sample.get(prefix+n) is None or sample.get(prefix+n)!=sample.get(prefix+n+'_start'):
                    failures.append(n+' missing/changing')
        diagnostic=(f'reference 0x{entry:02X}; record entry {sample.get(prefix+"entry")}; '
                    f'appearance/type ID {appearance}; definition index {sample.get(prefix+"behavior")}; '
                    f'allocation {sample.get(prefix+"allocated")}; checks: '+(', '.join(failures) or 'accepted'))
        decoded = catalog['appearance'].get(appearance) if valid else None
        label = (decoded if decoded else f'Unknown model {appearance:04X}' if valid and isinstance(appearance,int)
                 else names[entry]+' [table fallback]' if entry in names else f'Unknown entry {entry:02X}')
        source = 'runtime appearance/model' if decoded else 'unmapped runtime model' if valid else 'difficulty table fallback' if entry in names else 'unknown'
        items.append(dict(index=entry, name=label, label_source=source, valid=valid,diagnostic=diagnostic,
            world_entry_match=world_entry_match,held_record=held_record,
            a=sample.get(prefix+'a'), b=sample.get(prefix+'b'), uses=sample.get(prefix+'uses'),
            appearance=appearance, behavior=sample.get(prefix+'behavior'), collected=sample.get(prefix+'collected'),
            **item_details(appearance,sample.get(prefix+'behavior'),sample.get('resource_scenario'),valid)))
    for item in items:
        item['item_id'],item['personal_owner']=personal_identity(item['appearance'],sample.get('resource_scenario'),item['valid'])
    by_entry = {item['index']: item for item in items}
    inventory = []
    equipped = sample.get('equipped')
    for i in range(9):
        entry = sample.get(f'inventory_{i}', 0)
        item = by_entry.get(entry)
        inventory.append(dict(slot=('Personal' if i == 4 else f'Personal +{i-4}' if i > 4 else f'Slot {i+1}'),
            entry=entry, name='Empty' if not entry else item['name'] if item else names[entry]+' [table fallback]' if entry in names else f'Unknown entry {entry:02X}',
            label_source='empty' if not entry else item['label_source'] if item else 'difficulty table fallback' if entry in names else 'unknown',
            diagnostic=item['diagnostic'] if item else 'Referenced record not sampled' if entry else 'Empty',
            uses=item['uses'] if item and item['valid'] else None,
            item_id=item['item_id'] if item and item['valid'] else None,
            personal_owner=item['personal_owner'] if item and item['valid'] else None,
            category=item['category'] if item and item['valid'] else 'Unknown',
            quantity_kind=item['quantity_kind'] if item and item['valid'] else 'Unit unknown',
            capacity=item['capacity'] if item and item['valid'] else None,
            equipped='Equipped (entry match)' if entry and entry == equipped else ''))
        if f'inventory_{i}_end' in sample and sample[f'inventory_{i}_end']!=entry:
            inventory[-1].update(name='Changing / unavailable',uses=None,capacity=None,
                category='Unknown',item_id=None,personal_owner=None,equipped='')
    enemies = []
    player_height=sample.get('position_height')
    if not (isinstance(player_height,(int,float)) and math.isfinite(player_height) and
            sample.get('player_allocated') and sample.get('player_allocated')==sample.get('player_allocated_start')):
        player_height=None
    for i, base in enumerate(enemy_bases):
        prefix = f'enemy_{i}_'
        allocated=sample.get(prefix+'allocated')
        if not allocated or sample.get(prefix+'allocated_start') != allocated: continue
        pool_index=(base+0x40-CREATURE_POOL_START)//CREATURE_STRIDE
        in_pool=(base+0x40-CREATURE_POOL_START)%CREATURE_STRIDE==0 and 0<=pool_index<CREATURE_COUNT
        if in_pool and sample.get(prefix+'pool_id') != pool_index: continue
        ea, eb = sample.get(prefix+'a'), sample.get(prefix+'b')
        position_valid=finite_position(ea,eb) and not (ea==0 and eb==0)
        height=sample.get(prefix+'height')
        if not (position_valid and isinstance(height,(int,float)) and math.isfinite(height)):height=None
        kind = sample.get(prefix+'type')
        variant=sample.get(prefix+'variant')
        identity_stable=(kind is not None and sample.get(prefix+'type_start')==kind
                         and variant is not None and sample.get(prefix+'variant_start')==variant)
        type_label,model_name=identity(kind,variant,identity_stable)
        category, action, phase = (sample.get(prefix+n) for n in ('action_category','action_id','action_phase'))
        stable = all(sample.get(prefix+n) is not None and sample.get(prefix+n)==sample.get(prefix+n+'_start')
                     for n in ('action_category','action_id','action_phase','paired_pointer'))
        callback=sample.get(prefix+'behavior_handler')
        callback_stable=(callback==sample.get(prefix+'behavior_handler_start')
                         and sample.get(prefix+'type_start')==kind)
        if (stable and (callback is None or callback==0x6C69D0 and callback_stable)
                and body_removal_state(kind,category,action)): continue
        movement = 'not measured'
        if (position_valid and previous and dt and dt > 0 and previous.get('resource_room') == sample.get('resource_room')
                and previous.get(prefix+'allocated') and previous.get(prefix+'type') == kind
                and finite_position(previous.get(prefix+'a'), previous.get(prefix+'b'))):
            distance = math.hypot(ea-previous[prefix+'a'], eb-previous[prefix+'b'])
            movement = 'moving' if distance > 0.5 else 'position unchanged'
        enemies.append(dict(slot=pool_index if in_pool else i+1, base=f'0x{base:08X}',
            structure=f'0x{base+0x40:08X}', update_gate=sample.get(prefix+'update_gate'),
            a=ea, b=eb, height=height,
            facing=facing(sample.get(prefix+'heading'),identity_stable),
            health=sample.get(prefix+'health'),
            type=type_label,type_raw=kind,variant=variant,model_name=model_name,
            action_category=category, action_id=action, action_phase=phase, action_stable=stable,
            action=enemy_action(kind,category,action,phase,stable,
                callback,callback_stable), movement=movement,
            behavior_handler=callback,
            behavior_handler_stable=callback_stable,
            flags=sample.get(prefix+'flags'), animation_selector=sample.get(prefix+'animation_selector'),
            animation_clip=sample.get(prefix+'animation_clip'), paired_pointer=sample.get(prefix+'paired_pointer'),
            target_pointer=sample.get(prefix+'target_pointer'),
            position_valid=position_valid,
            window_segment=display_segment(sample,base+0x40),
            distance=math.hypot(ea-a, eb-b) if position_valid and finite_position(a, b) else None,
            on_map=bool(position_valid and room and contains(room, ea, eb)),
            location=('Position unavailable' if not position_valid else
                      'Inside mesh' if room and contains(room,ea,eb) else 'Outside mesh / room unknown')))

    visible = [item for item in items if item['valid']
               and item['world_entry_match']
               and item['collected'] == 0 and item['appearance'] >= 0
               and world_item_visible(rid,scenario.get('rooms',{}),item['appearance'],item['a'],item['b'],contains)
               and (item['a'] != 0 or item['b'] != 0)]
    status = [name for i, mask, name in STATUS_BITS if sample.get(f'status_{i}', 0) & mask]
    character = sample.get('character', -1)
    character_stable=(character==sample.get('character_start')==sample.get('character_end'))
    maximum = virus_max if virus_max is not None else VIRUS_DENOMINATORS.get(character) if character_stable else None
    virus = sample.get('virus')
    percentage = (100*virus/maximum if maximum and isinstance(virus, (int, float))
                  and math.isfinite(virus) and 0<=virus<=0xFFFFFFFF else None)
    events = [label for word, mask, label in catalog['events'] if sample.get(f'events_{word}', 0) & mask]
    collision_owners={int(e['structure'],16) for e in enemies}
    collisions=[c for c in sample.get('_enemy_collision_probe',[])
                if isinstance(c.get('actor'),str) and int(c['actor'],16) in collision_owners]
    return dict(room=rid, runtime_room=resource_id(sample), room_status=confidence, room_matches=matches,
                collisions=collisions,
                difficulty=difficulty, difficulty_source=difficulty_source,
                doors=mapped_doors(room,rid,sample) if room else [], inventory=inventory,
                enemies=enemies, visible_items=visible, items=items,
                static_items=static_placements(rid,difficulty),status=status,events=events,
                player_height=player_height,height_status='PROBABLE vertical coordinate; live elevation correlation pending',
                character=CHARACTERS[character] if 0 <= character < len(CHARACTERS) else f'Character {character}',
                door_transition=door_transition(sample), ui=ui_context(sample),
                player_facing=facing(sample.get('heading'), bool(sample.get('player_allocated'))
                    and sample.get('player_allocated')==sample.get('player_allocated_start')
                    and character_stable),
                virus_percentage=percentage, virus_maximum=maximum,
                virus_maximum_source=('Explicit override' if virus_max is not None else
                    f'BIN/2.dat table 0x{0x776C00+4*character:08X}' if maximum else
                    'Unknown character / changing identity'), sample=sample)


def source_address(address, player=1):
    return f'0x{address+(player-1)*0x1100:08X}'


def zombie_grab(view, player=1):
    """Reciprocal pair + player mode + zombie action; live validation pending."""
    target = 0x4C5E10 + (player-1)*0x1100
    s = view['sample']
    source = f'0x{target+0xB3C:08X} (player pair); mode 0x{target+0x54B:08X}'
    if any(s.get(n) is None or s.get(n)!=s.get(n+'_start') or s.get(n)!=s.get(n+'_end')
           for n in ('paired_pointer','paired_mode')):
        return 'Unknown (pair changing / unavailable)',source
    for e in view['enemies']:
        if e['type_raw']!=1 or s['paired_pointer']!=int(e['structure'],16): continue
        base=int(e['base'],16)
        source += f'; enemy pair 0x{base+0xB7C:08X}; action 0x{base+0x48:08X}–0x{base+0x4A:08X}'
        if not e['action_stable']: return 'Unknown (enemy action changing)',source
        if e.get('behavior_handler') is not None and (
                e['behavior_handler']!=0x6C69D0 or not e.get('behavior_handler_stable')):
            return 'Unknown (alternate/changing enemy behavior callback)',source
        if e['paired_pointer']!=target or s['paired_mode']!=0xB0:
            return 'Unknown (pair not corroborated)',source
        cat, action, phase = e['action_category'],e['action_id'],e['action_phase']
        if cat==2 and (action in (0,1) and phase in range(1,6) or action==2 and phase in (1,2,3)):
            return f'Yes · paired hold (enemy {e["slot"]}; code-traced)',source
        if cat==2 and (action in (0,1) and phase in (6,7) or action==2 and phase in (4,5)):
            return f'Release / recovery (enemy {e["slot"]})',source
        return 'Unknown (paired action not decoded)',source
    if s['paired_mode']==0xB0:
        return 'Unknown (paired enemy unavailable)',source
    return 'No',source


def aim_candidate(sample):
    """User-observed aim labels; inactive/changing actors remain unknown."""
    names=('player_allocated','action_category','action_id','action_phase')
    if any(sample.get(n) is None or sample[n]!=sample.get(n+'_start') for n in names):
        return 'Unknown (changing / unavailable)'
    if not sample['player_allocated']:
        return 'Unknown (player inactive)'
    if sample['action_category']!=2:
        return 'Not aiming'
    if any(sample.get(n) is None or sample[n]!=sample.get(n+'_start')
           for n in ('aim_angle','aim_band')):
        return 'Unknown (changing / unavailable)'
    angle,band=sample['aim_angle'],sample['aim_band']
    if not isinstance(angle,int) or not -32768<=angle<=32767 or band not in (0,1,2):
        return 'Unknown (unrecognized candidate values)'
    direction=('Looking up [obs]' if angle>0 else 'Looking down [obs]' if angle<0
               else 'Level [prob.]')
    return f'{direction}; angle {angle}; band {band}'


def player_rows(view, player=1, previous=None):
    """High-level observations only; unresolved action codes are not states."""
    s = view['sample']
    addr = lambda address: source_address(address,player)
    flag = lambda byte,mask: ('Unknown' if s.get(f'status_{byte}') is None
                            else 'Yes' if s[f'status_{byte}']&mask else 'No')
    grab, grab_source = zombie_grab(view,player)
    equipped_entry=s.get('equipped')
    equipped_item=next((item for item in view['inventory']
                        if item['entry'] and item['entry']==equipped_entry and item['equipped']),None)
    equipped_label=(f"{equipped_item['name']} (entry {equipped_entry:02X})" if equipped_item else
                    'Unknown / unavailable' if equipped_entry is None else
                    'No equipped entry (00)' if equipped_entry==0 else
                    f'Unknown / changing entry {equipped_entry:02X}')
    return [('Character',view['character'],addr(0x4C69C0)),
            ('UI context',view.get('ui',ui_context(s))['name']+(' / item menu' if view.get('ui',{}).get('submenu') else ''),
             '0x007B6CA4 u8; active 0x004DB3AE u8; submenu 0x007B6CA2 u8'),
            ('Equipped item',equipped_label,addr(0x4C6A9C)),
            ('Health',s.get('health'),addr(0x4C6350)),
            ('Virus',f'{view["virus_percentage"]:.2f}%' if view['virus_percentage'] is not None
             else f'{fmt(s.get("virus"))} (percentage unavailable)',addr(0x4C69D4)),
            ('Position',f'A {fmt(s.get("position_a"))}, B {fmt(s.get("position_b"))}',
             f'{addr(0x4C5E48)} / {addr(0x4C5E50)}'),
            ('Elevation Y [prob.]',view['player_height'],addr(0x4C5E4C)),
            ('Facing yaw',facing_label(view['player_facing']),addr(0x4C5EA2)+' i16; 0°=+B, 90°=+A'),
            ('Aim direction',aim_candidate(s),f'{addr(0x4C69F0)} i16 / {addr(0x4C69F5)} u8'),
            ('Going through door',view['door_transition']['label'],
             f'{addr(0x4C5E18)}–{addr(0x4C5E1A)}; variant {addr(0x4C68C9)}; traversal {addr(0x4C68CA)}'),
            ('Bleeding',flag(0,2),f'{addr(0x4C69C8)} & 0x02'),
            ('Downed',flag(0,8),f'{addr(0x4C69C8)} & 0x08'),
            ('Grabbed by zombie',grab,grab_source),
            ('Enemy-contact immunity',flag(1,16),f'{addr(0x4C69C9)} & 0x10'),
            ('Current action',player_action(s),
             f'{addr(0x4C5E18)}–{addr(0x4C5E1A)}; clips {addr(0x4C6002)} / {addr(0x4C6022)}')]


def item_source(entry, inventory_slot=None, player=1):
    base = 0x3E1C60+(entry-1)*0x3C
    record = (f'type 0x{base+2:08X}; uses 0x{base+0x20:08X}; '
              f'pickup 0x{base+0x24:08X}') if entry else ''
    slot = source_address(0x4C6AA4+inventory_slot,player) if inventory_slot is not None else ''
    return '; '.join(value for value in (slot,record) if value)


def enemy_source(enemy):
    base = int(enemy['base'],16)
    return (f'HP 0x{base+0x580:08X}; action 0x{base+0x48:08X}–0x{base+0x4A:08X}; '
            f'selector 0x{base+0x560:08X}; clip 0x{base+0x232:08X}; flags 0x{base+0x586:08X}; '
            f'position 0x{base+0x78:08X} / 0x{base+0x80:08X}; candidate height 0x{base+0x7C:08X}; type 0x{base+0x43:08X}; '
            f'variant 0x{base+0xC12:08X}; heading 0x{base+0xD2:08X} i16; '
            f'target 0x{base+0x64:08X}; pair 0x{base+0xB7C:08X}')


def worker(port, hz, fields, stop, messages):
    pine = None
    def post(kind, value):
        try: messages.put_nowait((kind, value))
        except queue.Full:
            try: messages.get_nowait()
            except queue.Empty: pass
            messages.put_nowait((kind, value))
    try:
        pine = ReadOnlyPine(port); pine.sock.settimeout(1)
        serial = pine.string(12)
        if serial.replace('_', '-').replace('.', '') != 'SLUS-20984': raise RuntimeError(f'Wrong game: {serial}')
        post('connected', serial)
        while not stop.is_set():
            if pine.string(12).replace('_', '-').replace('.', '') != 'SLUS-20984':
                raise RuntimeError('Game changed; disconnecting unsupported memory layout')
            read_started_ns=time.perf_counter_ns()
            row = pine.snapshot(fields)
            if row['emulator_status_raw'] not in (0, 1): raise RuntimeError('Game is not loaded')


            missing=sorted({row.get(f'inventory_{i}') for i in range(9)
                if isinstance(row.get(f'inventory_{i}'),int) and 1<=row[f'inventory_{i}']<=255
                and f'item_{row[f"inventory_{i}"]}_entry' not in row})
            if not stop.is_set():
                extra=[]
                specs=(('allocated_start',-4,'B'),('entry_start',0,'B'),
                    ('appearance_start',2,'H'),('behavior_start',0x27,'B'),
                    ('entry',0,'B'),('appearance',2,'H'),('a',4,'f'),('b',12,'f'),
                    ('uses',0x20,'H'),('collected',0x24,'B'),('behavior',0x27,'B'),('allocated',-4,'B'))
                for entry in missing:
                    base=0x3E1C60+(entry-1)*0x3C
                    for name,off,fmt in specs:
                        extra.append((f'item_{entry}_{name}',{'B':0,'H':1,'f':2}[fmt],base+off,fmt))
                extra.extend((name+'_end',op,address,fmt) for name,op,address,fmt in fields
                             if name.startswith('inventory_'))
                row.update(pine.snapshot(extra))
            row['_elephant_window_probe'] = capture_elephant_window(pine, row)
            row['_enemy_collision_probe'] = capture_enemy_collisions(pine, row)
            row['_monotonic'] = time.monotonic()
            row['_read_started_ns']=read_started_ns
            row['_read_finished_ns']=time.perf_counter_ns()
            post('sample', row)
            if stop.wait(1/hz): break
    except (OSError, ValueError, RuntimeError, struct.error) as exc: post('error', str(exc))
    finally:
        if pine: pine.sock.close()
        post('ended', None)


class Dashboard:
    def __init__(self, root, scenario, catalog, args):
        self.root, self.scenario, self.catalog, self.args = root, scenario, catalog, args
        self.sample = self.previous = self.view = None
        self.messages = queue.Queue(maxsize=2); self.stop = threading.Event(); self.thread = None
        self.difficulty = tk.StringVar(value=args.difficulty)
        self.connection = tk.StringVar(value='OFFLINE — Connect reads memory only; paused game supported')
        self.summary = tk.StringVar(value='No sample yet'); self.room_label = tk.StringVar(value='Current room: unavailable')
        self.center = [0., 0.]; self.scale = 1.; self.last_room = None; self.drag = None
        root.title('Outbreak File #2 · Training observations · READ ONLY'); root.geometry('1450x920')
        root.configure(bg='#111827'); root.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style(root); style.theme_use('clam')
        style.configure('.', background='#172235', foreground='#e5edf7', fieldbackground='#1d2c42')
        style.configure('Treeview', background='#172235', foreground='#e5edf7', fieldbackground='#172235', rowheight=25)
        style.configure('Treeview.Heading', background='#263c56', foreground='white')
        bar = ttk.Frame(root, padding=10); bar.pack(fill='x')
        ttk.Button(bar, text='Connect', command=self.connect).pack(side='left')
        ttk.Button(bar, text='Disconnect', command=self.disconnect).pack(side='left', padx=6)
        ttk.Label(bar, text='Room: automatic · live resource ID').pack(side='left', padx=(16, 4))
        ttk.Label(bar, text='Difficulty:').pack(side='left', padx=(16,4))
        choice = ttk.Combobox(bar, textvariable=self.difficulty, values=['AUTO',*DIFFICULTIES], state='readonly', width=12)
        choice.pack(side='left'); choice.bind('<<ComboboxSelected>>', lambda e:self.refresh())
        ttk.Button(bar, text='Fit current room', command=self.fit).pack(side='left', padx=8)
        ttk.Button(bar, text='Save snapshot', command=self.save_snapshot).pack(side='left', padx=4)
        ttk.Label(root, textvariable=self.connection, padding=(10, 3)).pack(fill='x')
        ttk.Label(root, textvariable=self.summary, padding=(10, 5)).pack(fill='x')
        body = ttk.Panedwindow(root, orient='horizontal'); body.pack(fill='both', expand=True, padx=10)
        left = ttk.Frame(body); right = ttk.Frame(body); body.add(left, weight=1); body.add(right, weight=2)
        def initial_split(event):
            if event.width<=1:return
            body.unbind('<Configure>')
            body.after_idle(lambda:body.sashpos(0,body.winfo_width()//3))
        body.bind('<Configure>',initial_split)
        ttk.Label(left, textvariable=self.room_label, wraplength=800, padding=6).pack(fill='x')
        self.canvas = tk.Canvas(left, background='#0b1220', highlightthickness=0); self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda e:self.draw()); self.canvas.bind('<MouseWheel>', self.zoom)
        self.canvas.bind('<ButtonPress-1>', lambda e:setattr(self, 'drag', (e.x,e.y,*self.center)))
        self.canvas.bind('<B1-Motion>', self.pan)
        ttk.Label(left, text='Purple: player · Red: enemy · Cyan filled: live item · Cyan hollow: static placement [?]\nGray: walls · Blue: ground · Doors: orange locked · green unlocked · blue open · yellow moving · gray unknown\nOnly the automatically detected room is shown. Hover markers for details. Drag to pan, scroll to zoom.', padding=8).pack(fill='x')
        self.hover = tk.StringVar(value=''); ttk.Label(left, textvariable=self.hover, wraplength=700, padding=6).pack(fill='x')
        self.show_static_items=tk.BooleanVar(value=True)
        ttk.Checkbutton(left,text='Show static item candidates (hollow cyan; availability unverified)',
            variable=self.show_static_items,command=self.draw).pack(anchor='w',padx=8)
        notebook = ttk.Notebook(right); notebook.pack(fill='both', expand=True)
        self.notebook=notebook
        self.tables = {}
        self.row_details = {}
        for name, columns in [('Player', ('Field','Value','Source address')),
                ('Inventory', ('Slot','Item','Item ID','Character','Category','Quantity','Meaning','Capacity','Equipped','Source address')),
                ('Enemies', ('ID','Type','HP','Action','Category/ID','Phase','Selector','Clip','Flags','Motion','Distance','Height Y [prob.]','Facing yaw','Location','Source address')),
                ('Items', ('ID','Item','Category','Quantity','Meaning','Capacity','State','Source address')), ('Progress', ('Event','Source address')),
                ('Placements', ('ID','Item','Item ID','Quantity','State','Source address')),
                ('Doors', ('ID','Target','HP','Open/closed','Lock','Source address')),
                ('Episode', ('Field','Value','Source address'))]:
            frame = ttk.Frame(notebook); notebook.add(frame, text=name)
            tree = ttk.Treeview(frame, columns=columns, show='headings')
            for column in columns:
                widths = {'Item':210,'Action':360,'Category/ID':100,'Selector':90,'Field':260,'Value':320,'Event':470,'ID':150,'Target':120,'Binding':210,
                          'Type':150,'Category':180,'Meaning':230,'State':310,'Center XYZ':260,'Damage active':140,'Equipped':175,'Motion':145,'Distance':90,'Location':210,'Source address':380}
                tree.heading(column, text=column); tree.column(column, width=widths.get(column,65), minwidth=50, stretch=False)
            tree.bind('<<TreeviewSelect>>', lambda e,n=name:self.show_row_details(n))
            scrollbar = ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
            tree.configure(yscrollcommand=scrollbar.set); scrollbar.pack(side='right',fill='y'); tree.pack(fill='both',expand=True)
            horizontal = ttk.Scrollbar(frame, orient='horizontal', command=tree.xview); horizontal.pack(fill='x'); tree.configure(xscrollcommand=horizontal.set)
            self.tables[name] = tree
        detail_frame=ttk.LabelFrame(right,text='Full details · select a row',padding=5)
        detail_frame.pack(fill='x')
        detail_actions=ttk.Frame(detail_frame);detail_actions.pack(fill='x')
        ttk.Button(detail_actions,text='Copy details',command=lambda:self.copy_details(all_text=True)).pack(side='right')
        ttk.Button(detail_actions,text='Select all',command=self.select_details).pack(side='right',padx=4)
        self.details=tk.Text(detail_frame,height=6,wrap='word',background='#172235',
                             foreground='#e5edf7',relief='flat',state='disabled',takefocus=True,
                             exportselection=False)
        self.details.bind('<Control-a>',self.select_details)
        self.details.bind('<Control-c>',self.copy_details)
        self.details.bind('<MouseWheel>',self.scroll_details)
        self.details.bind('<Button-4>',lambda event:self.scroll_details(event,units=-3))
        self.details.bind('<Button-5>',lambda event:self.scroll_details(event,units=3))
        detail_menu=tk.Menu(self.details,tearoff=False)
        detail_menu.add_command(label='Copy selection',command=self.copy_details)
        detail_menu.add_command(label='Copy all details',command=lambda:self.copy_details(all_text=True))
        detail_menu.add_command(label='Select all',command=self.select_details)
        self.details.bind('<Button-3>',lambda event:detail_menu.tk_popup(event.x_root,event.y_root))
        detail_scroll=ttk.Scrollbar(detail_frame,orient='vertical',command=self.details.yview)
        self.details.configure(yscrollcommand=detail_scroll.set)
        detail_scroll.pack(side='right',fill='y');self.details.pack(fill='both',expand=True)
        self.set_details('Select a row for full values and addresses. [prob.] = probable; [?] = unverified.\nObserved movement labels were verified for Alyssa; phases and other humans remain unverified.')
        notebook.bind('<<NotebookTabChanged>>',lambda e:self.show_row_details(notebook.tab(notebook.select(),'text')))
        root.after(100, self.poll)

    def connect(self):
        if self.thread and self.thread.is_alive(): return
        self.stop = threading.Event(); self.messages = queue.Queue(maxsize=2)
        self.sample = self.previous = self.view = None; self.last_room = None; self.draw()
        self.inventory_diagnostic_signature=None
        for name in self.tables: self.table(name, [])
        self.summary.set('Waiting for fresh memory sample'); self.room_label.set('Current room: unavailable')
        self.connection.set('Connecting…')
        self.thread = threading.Thread(target=worker, args=(self.args.port,self.args.hz,
            build_fields(self.args.player,self.args.item_count,self.args.enemy_bases,self.scenario),self.stop,self.messages), daemon=True)
        self.thread.start()

    def disconnect(self):
        self.stop.set(); self.connection.set('DISCONNECTED — last sample retained (stale)')

    def save_snapshot(self):
        """Save only the latest already-read dashboard sample; never query or control the game."""
        if self.sample is None:
            self.set_details('No sample available. Connect before saving a snapshot.');return
        folder=ROOT/'derived/runtime';folder.mkdir(parents=True,exist_ok=True)
        path=folder/('dashboard_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json')
        invalid=[key for key,value in self.sample.items() if isinstance(value,float) and not math.isfinite(value)]
        sample={key:(None if key in invalid else value) for key,value in self.sample.items()}
        path.write_text(json.dumps(dict(kind='dashboard_snapshot',player=self.args.player,
            connection=self.connection.get(),sample=sample,nonfinite_fields=invalid,
            note='Latest sample may be stale; no new memory read or game input.'),
            indent=2,allow_nan=False)+'\n',encoding='utf-8')
        self.set_details(f'Saved snapshot:\n{path}\nConnection: {self.connection.get()}\nLatest sample only; no memory writes or controls.')

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == 'sample' and not self.stop.is_set():
                    self.previous, self.sample = self.sample, value; self.refresh()
                    state = 'PAUSED' if value['emulator_status_raw'] == 1 else 'RUNNING'
                    self.connection.set(f'LIVE · {state} · {self.args.hz:g} Hz · READ ONLY')
                elif kind == 'error': self.connection.set('ERROR — '+value+' · last sample stale')
        except queue.Empty: pass
        self.root.after(100, self.poll)

    def table(self, name, rows):
        tree = self.tables[name]
        if name=='Player':tree.tag_configure('door_transition_muted',foreground='#6b7280')
        selected=tree.selection()
        selected_key=tree.item(selected[0],'values')[0] if selected else None
        tree.delete(*tree.get_children());self.row_details[name]={}
        for row in rows:
            full=[str(fmt(value)) for value in row]
            values=[compact_cell(value,column,name=='Player' and row[0]=='Current action' and column=='Value')
                    for value,column in zip(row,tree['columns'])]
            muted=(name=='Player' and row[0]=='Current action' and
                   (getattr(self,'view',None) or {}).get('door_transition',{}).get('active') is True)
            item=tree.insert('', 'end', values=values,
                             tags=('door_transition_muted',) if muted else ())
            self.row_details[name][item]=full
            if selected_key is not None and values[0]==selected_key:tree.selection_set(item)
        if tree.selection() or selected_key is not None:self.show_row_details(name)

    def select_details(self, event=None):
        self.details.tag_add('sel','1.0','end-1c');self.details.focus_set()
        return 'break'

    def copy_details(self, event=None, all_text=False):
        if all_text:
            text=self.details.get('1.0','end-1c')
        else:
            selection=self.details.tag_ranges('sel')
            if not selection:return 'break'
            text=self.details.get(*selection)
        self.root.clipboard_clear();self.root.clipboard_append(text)
        return 'break'

    def scroll_details(self, event, units=None):
        if units is None:
            units=-max(1,abs(event.delta)//120)*(1 if event.delta>0 else -1)
        self.details.yview_scroll(units,'units')
        return 'break'

    def set_details(self, text, preserve_view=False):

        if self.details.get('1.0','end-1c')==text:return
        view=self.details.yview()[0]
        selection=self.details.tag_ranges('sel') if preserve_view else ()
        self.details.configure(state='normal');self.details.delete('1.0','end')
        self.details.insert('1.0',text);self.details.configure(state='disabled')
        if preserve_view:
            self.details.yview_moveto(view)
            if selection:self.details.tag_add('sel',*selection)
        else:self.details.yview_moveto(0)

    def show_row_details(self, name):
        if self.notebook.tab(self.notebook.select(),'text')!=name:return
        tree=self.tables[name];selected=tree.selection()
        if not selected:
            self.set_details('Select a row for full values and addresses.');return
        values=self.row_details.get(name,{}).get(selected[0])
        if values:
            key=(name,values[0])
            self.set_details('\n'.join(f'{column}: {value}' for column,value in zip(tree['columns'],values)),
                             preserve_view=getattr(self,'detail_key',None)==key)
            self.detail_key=key

    def refresh(self):
        if not self.sample: return
        dt = self.sample.get('_monotonic',0)-self.previous.get('_monotonic',0) if self.previous else None
        self.view = model(self.sample,self.scenario,self.catalog,self.difficulty.get(),
                          self.args.enemy_bases,self.previous,dt,self.args.virus_max)
        v, s = self.view, self.sample
        unresolved=[i for i in v['inventory'] if i['name'].startswith('Unknown entry')]
        if unresolved and '_monotonic' in s:
            entries=sorted({i['entry'] for i in unresolved})
            signature=(s.get('character'),tuple(entries))
            if getattr(self,'inventory_diagnostic_signature',None)!=signature:

                selected={k:value for k,value in s.items() if k.startswith('inventory_') or
                          k in ('character','resource_scenario','difficulty_raw','_monotonic') or
                          any(k.startswith(f'item_{entry}_') for entry in entries)}
                selected={k:(None if isinstance(value,float) and not math.isfinite(value) else value)
                          for k,value in selected.items()}
                try:
                    path=ROOT/'derived/runtime/unresolved_inventory.json';path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(json.dumps(dict(kind='unresolved_inventory',player=self.args.player,
                        recorded_at=datetime.now(timezone.utc).isoformat(),sample=selected,
                        failures=[dict(slot=i['slot'],entry=i['entry'],diagnostic=i['diagnostic']) for i in unresolved],
                        note='Already-read fields only; no extra memory reads or writes.'),indent=2,allow_nan=False)+'\n',encoding='utf-8')
                    self.inventory_diagnostic_signature=signature
                except OSError:
                    pass
        virus_label = f'{fmt(v["virus_percentage"])}%' if v['virus_percentage'] is not None else 'percentage unavailable'
        self.summary.set(f'{v["character"]} · Difficulty {v["difficulty"] or "UNKNOWN"} · HP {s.get("health")} · Virus {virus_label}')
        self.room_label.set(f'Room {v["runtime_room"] or "UNKNOWN"} · {ROOM_NAMES.get(v["runtime_room"], "")} · auto @0x0030095A / 0x0030095C / 0x0030095E')
        self.table('Player',player_rows(v,self.args.player,self.previous))
        self.table('Inventory', [(i['slot'],i['name'],i['item_id'],i['personal_owner'],i['category'],i['uses'],i['quantity_kind'],i['capacity'],i['equipped'],
                    item_source(i['entry'],slot,self.args.player)+' · '+i['diagnostic']) for slot,i in enumerate(v['inventory'])])
        self.table('Enemies', [(e['slot'],e['type'],e['health'],e['action'],
                    f'{fmt(e["action_category"])}/{fmt(e["action_id"])}',e['action_phase'],
                    f'0x{e["animation_selector"]:04X}' if e['animation_selector'] is not None else None,
                    e['animation_clip'],f'0x{e["flags"]:04X}' if e['flags'] is not None else None,e['movement'],
                    e['distance'],e['height'],facing_label(e['facing']),e['location'],enemy_source(e)) for e in v['enemies']])
        self.table('Items', [(f'{i["index"]:02X}',i['name'],i['category'],i['uses'],i['quantity_kind'],i['capacity'],item_state(i),item_source(i['index']))
                    for i in v['visible_items']])
        self.table('Placements',[(i['placement_id'],i['name'],i['item_id'],i['expected_quantity'],i['status'],
            f'item040.dat placement {i["placement_id"]}; predicted offline entry {i["predicted_runtime_entry"]}; '
            f'anchor {i["position"]}; alternate {i["alternate_position"]}') for i in v['static_items']])
        self.table('Progress', [(completion_monitor(s),'0x003D4EF8 / 0x003D4EFC; count 0x003D4F04 u8')] + ([(label,f'{0x3D4EF8+word*4:#010x} & {mask:#010x}')
                    for word,mask,label in self.catalog['events'] if s.get(f'events_{word}',0)&mask]
                    or [('No recorded objectives (update timing unverified)','0x003D4EF8 / 0x003D4EFC')]))
        self.table('Doors', [(door['id'],door['target'],door['health'],door['state'],door['lock'],
            f'HP {door["health_slot"] or "unknown"}; {door["state_source"] or "state unknown"}')for door in v['doors']])
        self.table('Episode', [('Difficulty',v['difficulty'],'0x004DB44A'+(' (manual override)' if self.difficulty.get()!='AUTO' else '')),
            ('Recorded result score (may be stale)',s.get('score'),'0x003D4EB4'),
            ('Clear flag (live clear unverified)',s.get('clear_flag_raw',s.get('survivors')),'0x003D4EF6'),
            ('Failure latch (natural death verified)',s.get('failure_latch_raw'),'0x004DB437'),
            ('Special-item count',s.get('special_count'),'0x004DA1F9'),
            ])
        if self.last_room != v['room']:
            self.last_room = v['room']; self.fit()
        else: self.draw()

    def fit(self):
        if self.view and self.view['room']:
            xmin,xmax,zmin,zmax = room_bounds(self.scenario['rooms'][self.view['room']])
            self.center = [(xmin+xmax)/2,(zmin+zmax)/2]
            self.scale = min(max(1,self.canvas.winfo_width()-60)/max(1,xmax-xmin),max(1,self.canvas.winfo_height()-60)/max(1,zmax-zmin))
        self.draw()

    def screen(self, a, b):
        return self.canvas.winfo_width()/2+(a-self.center[0])*self.scale,self.canvas.winfo_height()/2-(b-self.center[1])*self.scale

    def facing_arrow(self,x,y,color,detail,direction):
        if direction is not None:


            arrow=self.canvas.create_line(x+5*direction['direction_a'],
                y-5*direction['direction_b'],x+13*direction['direction_a'],
                y-13*direction['direction_b'],fill=color,width=1.5,
                arrow=tk.LAST,arrowshape=(5,6,3),tags='facing')
            self.canvas.tag_bind(arrow,'<Enter>',lambda e,d=detail:self.hover.set(d))
            self.canvas.tag_bind(arrow,'<Leave>',lambda e:self.hover.set(''))

    def marker(self,a,b,color,label,detail,direction=None):
        x,y = self.screen(a,b)
        self.facing_arrow(x,y,color,detail,direction)
        obj = self.canvas.create_oval(x-6,y-6,x+6,y+6,fill=color,outline='#f8fafc',width=1)
        self.canvas.create_text(x+9,y-8,text=label,anchor='sw',fill=color,font=('Segoe UI',9))
        self.canvas.tag_bind(obj,'<Enter>',lambda e,d=detail:self.hover.set(d))
        self.canvas.tag_bind(obj,'<Leave>',lambda e:self.hover.set(''))

    def draw(self):
        c = self.canvas; c.delete('all')
        if not self.view or not self.view['room']:
            message = self.view['room_status'] if self.view else 'Connect to PCSX2 to read the current room automatically.'
            c.create_text(30,40,text=message,anchor='nw',fill='#d1dbea',font=('Segoe UI',12))
            return
        room = self.scenario['rooms'][self.view['room']]
        for kind in ('ground_candidate','wall_candidate'):
            for tri in room['geometry'][kind]['triangles']:
                points = [value for p in tri['vertices'] for value in self.screen(p[0],p[2])]
                c.create_polygon(*points,fill='#172c46' if kind=='ground_candidate' else '',outline='#294565' if kind=='ground_candidate' else '#8b97a8',width=1)
        for door in self.view['doors']:
            color=door_color(door)
            points = [value for a,b in door['polygon'] for value in self.screen(a,b)]
            region = c.create_polygon(*points,fill='',outline=color,width=3,tags='doors')
            x,y=self.screen(door['a'],door['b'])
            marker=c.create_polygon(x,y-7,x+7,y,x,y+7,x-7,y,fill=color,outline='#fff7ed',tags='doors')
            c.create_text(x+10,y-10,text=f'{door["id"]} · HP {fmt(door["health"])} · {door["state"]} · {door["lock"]}',anchor='sw',fill=color,font=('Segoe UI',9),tags='doors')
            detail=f'{door["id"]} → {door["target"]} · HP {fmt(door["health"])} @ {door["health_slot"] or "unknown"} · {door["state"]} · {door["lock"]} · {door["state_source"] or "state source unknown"}'
            for obj in (region,marker):
                c.tag_bind(obj,'<Enter>',lambda event,d=detail:self.hover.set(d))
                c.tag_bind(obj,'<Leave>',lambda event:self.hover.set(''))
        for item in self.view['visible_items']:
            self.marker(item['a'],item['b'],'#22d3ee',f'I{item["index"]:02X} {item["name"]}',f'{item["name"]} · {item["category"]} · quantity {item["uses"]} / {item["capacity"]} · {item["quantity_kind"]} · {item["change"] or item["definition_status"]} · {item_source(item["index"])}')
        if self.show_static_items.get():
            for item in self.view['static_items']:
                x,y=self.screen(item['position'][0],item['position'][2])
                marker=c.create_polygon(x,y-5,x+5,y,x,y+5,x-5,y,
                    fill='',outline='#22d3ee',width=2,tags='static_item')
                c.create_text(x+8,y+8,text=f'S{item["placement_id"]} {item["name"]} [?]',
                              anchor='nw',fill='#22d3ee')
                detail=f'{item["name"]} · {item["item_id"]} · {item["status"]} · anchor {item["position"]}'
                c.tag_bind(marker,'<Enter>',lambda event,d=detail:self.hover.set(d))
                c.tag_bind(marker,'<Leave>',lambda event:self.hover.set(''))
        for enemy in self.view['enemies']:
            segment=enemy.get('window_segment')
            if segment:
                start,end=segment['start_xyz'],segment['end_xyz']
                if contains(room,start[0],start[2]) or contains(room,end[0],end[2]):
                    x1,y1=self.screen(start[0],start[2]);x2,y2=self.screen(end[0],end[2])
                    detail=(f'E{enemy["slot"]} window collision candidate · UNVERIFIED anatomy/attack activation · '
                            f'node 33 · start XYZ {start} · end XYZ {end} · body marker remains separate')
                    line=c.create_line(x1,y1,x2,y2,fill='#fb7185',width=3,dash=(5,3),tags='window_collision')
                    marker=c.create_oval(x1-5,y1-5,x1+5,y1+5,fill='',outline='#fb7185',width=2,tags='window_collision')
                    c.create_text(x1+8,y1-8,text=f'E{enemy["slot"]} window [?]',anchor='sw',fill='#fb7185',tags='window_collision')
                    for obj in (line,marker):
                        c.tag_bind(obj,'<Enter>',lambda event,d=detail:self.hover.set(d))
                        c.tag_bind(obj,'<Leave>',lambda event:self.hover.set(''))
            if enemy['on_map']:
                self.marker(enemy['a'],enemy['b'],'#fb7185',f'E{enemy["slot"]} HP {enemy["health"]}',f'{enemy["type"]} · {enemy["action"]} · action {enemy["action_category"]}/{enemy["action_id"]} phase {enemy["action_phase"]} · {enemy["movement"]} · facing {facing_label(enemy["facing"])} · {enemy_source(enemy)}',enemy['facing'])
        for collision in self.view['collisions']:
            xyz=collision.get('center_xyz')
            if not collision.get('guards_stable') or not xyz or not contains(room,xyz[0],xyz[2]):continue
            state=collision.get('state','Unknown')
            color='#22d3ee' if state.startswith('Eligible') else '#fbbf24' if state=='Delayed' else '#94a3b8'
            x,y=self.screen(xyz[0],xyz[2]);radius=collision['radius_candidate']*self.scale
            obj=c.create_oval(x-radius,y-radius,x+radius,y+radius,fill='',outline=color,width=2,dash=(4,3),tags='enemy_collision')
            label=c.create_text(x+radius+5,y,text=f'E{collision["slot"]} C{collision["definition_id"]:02X} [?]',
                               anchor='w',fill=color,tags='enemy_collision')
            detail=(f'E{collision["slot"]} collision candidate · {state} · delay {collision.get("delay")} / '
                    f'lifetime {collision.get("lifetime")} update counts · node {collision["node"]} · '
                    f'center XYZ {xyz} · radius {collision["radius_candidate"]} [?] · damage active UNKNOWN')
            for target in (obj,label):
                c.tag_bind(target,'<Enter>',lambda event,d=detail:self.hover.set(d))
                c.tag_bind(target,'<Leave>',lambda event:self.hover.set(''))
        a,b = self.sample.get('position_a'),self.sample.get('position_b')
        if contains(room,a,b): self.marker(a,b,'#c084fc',self.view['character'],f'Player · A {a:.2f} · B {b:.2f} · facing {facing_label(self.view["player_facing"])} @ {source_address(0x4C5EA2,self.args.player)} i16',self.view['player_facing'])
        c.create_text(12,12,text=f'{self.view["room"]} · Items: {len(self.view["visible_items"])} live / '
                      f'{len(self.view["static_items"])} static candidates',anchor='nw',fill='#e2e8f0')

    def zoom(self,event):
        self.scale = min(20,max(.005,self.scale*(1.15 if event.delta>0 else 1/1.15))); self.draw()

    def pan(self,event):
        if self.drag:
            self.center=[self.drag[2]-(event.x-self.drag[0])/self.scale,self.drag[3]+(event.y-self.drag[1])/self.scale];self.draw()

    def close(self): self.stop.set(); self.root.destroy()


def fmt(value):
    if value is None: return 'unknown'
    if isinstance(value,float): return f'{value:.2f}'
    return str(value)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=28011);parser.add_argument('--hz',type=float,default=5)
    parser.add_argument('--scenario',type=Path,default=MAP)
    parser.add_argument('--difficulty',choices=['AUTO',*DIFFICULTIES],default='AUTO')
    parser.add_argument('--player',type=int,choices=range(1,5),default=1)
    parser.add_argument('--item-count',type=int,help='Override cheat-table extent; not a live allocation count')
    parser.add_argument('--enemy-bases',nargs='+',type=lambda value:int(value,0),default=list(ENEMY_BASES))
    parser.add_argument('--virus-max',type=float,help='Override the automatic base-character virus denominator')
    args=parser.parse_args()
    if not 1<=args.hz<=10 or (args.virus_max is not None and (not math.isfinite(args.virus_max) or args.virus_max<=0)):
        parser.error('Use 1..10 Hz and a finite positive virus maximum')
    catalog=load_catalog()
    if args.item_count is None:
        args.item_count=max(max(catalog['inventory'][f'Item Digits - Wild Things ({d})']) for d in DIFFICULTIES)
    build_fields(args.player,args.item_count,args.enemy_bases)
    scenario=json.loads(args.scenario.read_text(encoding='utf-8'))
    root=tk.Tk();Dashboard(root,scenario,catalog,args);root.mainloop()


if __name__=='__main__':main()
