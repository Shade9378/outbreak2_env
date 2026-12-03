"""Analyze cached captures and transition geometry without connecting to PCSX2."""
import json
import math
from pathlib import Path

from r020_validation_viewer import inside_polygon

ROOT = Path(__file__).resolve().parents[1]


def analyze():
    regions = json.loads((ROOT / 'derived/near_zoo_transition_tests.json').read_text())['regions']
    traces = []
    for path in sorted((ROOT / 'derived/runtime').glob('r020_transition_*.jsonl')):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        samples = [row for row in rows if row.get('kind') == 'sample']
        valid = [row for row in samples if all(math.isfinite(row[key]) for key in ('position_a', 'position_b')) and (row['position_a'], row['position_b']) != (0, 0)]
        matches = []
        for room, entries in regions.items():
            for region in entries:
                if 'candidate_target_room' not in region:
                    continue
                hits = [row for row in valid if inside_polygon(region['polygon_xz'], row['position_a'], row['position_b'])]
                if hits:
                    matches.append(dict(room=room, index=region['index'], target=region['candidate_target_room'], samples=len(hits), first_seconds=hits[0]['elapsed_seconds'], last_seconds=hits[-1]['elapsed_seconds']))
        fields = {}
        for key in ('health_raw', 'door1_state_raw', 'door1_lock_raw', 'door2_lock_raw', 'door3_lock_raw_unverified'):
            values = [row[key] for row in valid if key in row]
            fields[key] = dict(values=sorted(set(values)), changes=sum(a != b for a, b in zip(values, values[1:])))
        traces.append(dict(source=str(path.relative_to(ROOT)), samples=len(samples), zero_position_samples=len(samples)-len(valid), position_valid_samples=len(valid), transition_footprint_matches=matches, fields=fields))
    pairs = [(0x477D78, 0x4788F0), (0x477D80, 0x4788F8), (0x478280, 0x478DF8)]
    return dict(method='cached evidence only; footprint intersection is not transition verification', traces=traces, enemy_stride=dict(deltas=[hex(second-first) for first, second in pairs], candidate='0xB78', predicted_second_fields={name:hex(address+0xB78) for name,address in dict(record_base=0x477D00,type=0x477D43,unknown_active=0x477F20,animation_candidate=0x477F21,actor_id=0x477F22,type_copy=0x47828A).items()}, status='arithmetic consistency across three user-documented field pairs; second record not captured'), hypotheses=[
        dict(id='door_lock_masks', localization={'door1':'0x004DA318 mask 0x01','door2':'0x004DA30C mask 0x08','door3':'0x004DA324 mask 0x02 candidate'}, evidence='Door1 3 vs 2 agrees with bit0 distinction. Door2 13 vs 12 leaves bit3 set and changes bit0.', conclusion='Use bit masks rather than exact byte equality. Door2 bit0 function and door3 interpretation remain unresolved.', confidence='user-reported meanings with compatible captured values'),
        dict(id='door_runtime_stride', localization='0x004C38C4; candidate neighboring state fields every 0x10 bytes', evidence='Legacy watch configuration used 0x004C3844 through 0x004C39C4 at 0x10 intervals.', conclusion='Stride is a search hypothesis from prior probe configuration, not independently observed structure.', confidence='weak'),
        dict(id='items', localization={'base':'0x003E1C60','stride':'0x3C','position_a':'+0x04 f32','position_b':'+0x0C f32','count':'+0x20 u8','collected':'+0x24 u8','appearance':'+0x02 u16','behavior':'+0x27 u8'}, evidence='User address notes and current viewer implement collected=0 in world, 1 collected/held. No item snapshots exist in cached runtime traces.', conclusion='Preserve the discovered collected flag as user-reported. Entry index is not item type: several entries share names. Appearance/model code is a type candidate; behavior and other collected values remain unresolved.', confidence='documented localization; semantics not independently captured'),
        dict(id='enemy_type_conflict', localization='0x00477D43 u8; copy 0x0047828A', evidence='Address notes call 0x01 dog and 0x20 zombie; viewer calls 0x01 Zombie.', conclusion='Keep codes numeric until the contradictory mappings are resolved; do not select one from source labels alone.', confidence='confirmed source disagreement'),
        dict(id='enemy_liveness', localization='actor ID 0x00477F22 u16; health 0x00478280 i16', evidence='Viewer treats actor_id=0/zero coordinates as inactive and health=-1 as removal.', conclusion='These are implementation assumptions; no cached enemy trace establishes dead versus despawned versus unused slot.', confidence='unresolved'),
        dict(id='player_status', localization='0x004C69C8 through 0x004C69CB', evidence='50 unlabeled snapshots remain 00 00 02 00, with zero direct-byte/word mismatches.', conclusion='Packing is supported; constant trace cannot distinguish behavioral flag hypotheses. Retain user-reported masks.', confidence='representation supported; semantic discrimination unavailable'),
        dict(id='tick', localization='0x00830D08 candidate', evidence='No cached trace samples this address.', conclusion='No inference about rate, monotonicity, pause behavior or resets is possible from present data.', confidence='unresolved'),
        dict(id='stability', localization='all documented records', evidence='Two captures have no supplied character/scenario/restart labels; no item/enemy arrays captured.', conclusion='Do not extrapolate stride or addresses across all sessions. Player stride 0x1100 is supported arithmetically by four documented health addresses only.', confidence='cross-session generality unresolved'),
    ])


if __name__ == '__main__':
    result = analyze()
    destination = ROOT / 'derived/memory_hypothesis_analysis.json'
    destination.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
