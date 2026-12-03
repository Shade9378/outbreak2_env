"""Extract all r040 ground/wall meshes and available RDT door tables, read-only.

Only the named geometry members, RDT directories and section-10 tables are read.
Unsupported tables are reported, never replaced with invented geometry/doors.
"""
import argparse
import json
import re
import struct
from pathlib import Path
from inspect_r020 import ROOT, SOURCE, Reader
from build_r020_scenario import hits
from add_near_zoo_transitions import parse_regions

OUTPUT = ROOT / 'derived/wild_things_scenario.json'


def build(reader, members):
    entries = {e['name']: e for e in members}
    ids = sorted({name[1:-4] for name in entries if re.fullmatch(r'[gw]040\d{4}\.bin', name)})
    rdt_ids = {name[1:-4] for name in entries if re.fullmatch(r'r040\d{4}\.rdt', name)}
    rooms, errors = {}, []
    for rid in ids:
        geometry = {}
        for prefix, role in (('g', 'ground_candidate'), ('w', 'wall_candidate')):
            entry = entries.get(f'{prefix}{rid}.bin')
            if not entry:
                errors.append(f'{rid}: missing {role}')
                continue
            if entry['size'] > 2_000_000: raise ValueError('Geometry member exceeds read bound')
            try:
                mesh = hits(reader.read(entry['base'], entry['size'], 0, entry['size']).hex())
                mesh.update(source_member=entry['name'], role=role)
                geometry[role] = mesh
            except (ValueError, AssertionError, struct.error) as exc:
                errors.append(f'{rid}: {role} unsupported: {type(exc).__name__}: {exc}')
        if len(geometry) != 2: continue
        room = dict(geometry=geometry, doors=[], transitions=[], items=[], volumes=[],
                    display_name=None, identity_status='archive resource ID',
                    transition_status='no matching RDT; door coverage unknown')
        entry = entries.get(f'r{rid}.rdt')
        if entry:
            room['source_rdt'] = entry
            try:
                directory = reader.read(entry['base'], entry['size'], 0, 256)
                words = struct.unpack('<64I', directory)
                if any(words[i]+words[i+1] != words[i+2] for i in range(0,62,2)) or words[62]+words[63] != entry['size']:
                    raise ValueError('Noncontiguous RDT directory')
                offset, size = words[20:22]
                if not 8 <= size <= 65536: raise ValueError('Section-10 table size unsupported')
                rows = parse_regions(reader.read(entry['base'],entry['size'],offset,size),offset,rdt_ids,
                                     allow_degenerate_nontransitions=True)

                room['doors'] = [r for r in rows if r['kind_raw'] in (0,2)]
                for region in room['doors']:
                    if region['kind_raw']==2:
                        region.update(candidate_role='door_region',role_status='STATIC_SUPPORTED',
                                      interpretation='kind-2 door lookup path; destination unresolved')
                room['transitions'] = [r for r in rows if 'candidate_target_room' in r]
                room['interaction_region_candidates'] = [r for r in rows if r['kind_raw'] not in (0,2) and 'candidate_target_room' not in r]
                room['transition_status'] = 'section-10 parsed; runtime activation unverified'
                room['transition_section'] = dict(index=10,offset=offset,size=size,count=len(rows))
            except (ValueError, AssertionError, struct.error) as exc:
                room['transition_status'] = 'unsupported table; door coverage unknown'
                errors.append(f'{rid}: transitions unsupported: {type(exc).__name__}: {exc}')
        rooms[rid] = room
    return dict(scenario_group='040',scenario_name='Wild Things',rooms=rooms,
                coverage=dict(mesh_resource_ids=ids,rdt_resource_ids=sorted(rdt_ids),
                              mapped_resources=len(rooms),errors=errors),
                limitations=['Extracted collision geometry is not a validated navigation mask.',
                             'Variant resources without matching RDT have geometry only; no guessed door inheritance.',
                             'Room names beyond the original three are not labeled.',
                             'Viewer uses live item records and separately exported optional static candidates; availability and room variants are unverified.',
                             'Not all room transitions and geometry variants have been visited live.'],
                evidence=dict(game_bytes_read=reader.bytes_read,original_files_modified=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    metadata=json.loads((ROOT/'derived/wild_things_identification.json').read_text())
    group=next(g for g in metadata['groups'] if g['archive']['name']=='r040.afs')
    reader=Reader(SOURCE)
    try: scenario=build(reader,group['members'])
    finally: reader.f.close()
    args.output.write_text(json.dumps(scenario,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(scenario['coverage'],indent=2))
    print('Door regions:',sum(len(r['doors'])for r in scenario['rooms'].values()),
          'read bytes:',scenario['evidence']['game_bytes_read'])


if __name__=='__main__':main()
