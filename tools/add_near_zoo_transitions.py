"""Bounded three-RDT section-10 parser; default rebuild uses cached evidence.

--refresh reads only 256-byte directories + each small section-10 table.
No payload extraction, script execution, runtime actions or game-file writes.
"""
import argparse
import json
import struct
from inspect_r020 import ROOT, SOURCE, Reader
from r020_map_connections import candidate_connections

ROOM_IDS=('0400100','0400200','0400300')
CACHE=ROOT/'derived/near_zoo_transition_probes.json'


def probe():
    metadata=json.loads((ROOT/'derived/wild_things_identification.json').read_text())
    group=next(g for g in metadata['groups'] if g['archive']['name']=='r040.afs')
    reader=Reader(SOURCE);output={}
    try:
        for rid in ROOM_IDS:
            name=f'r{rid}.rdt';entry=next(e for e in group['members'] if e['name']==name)
            raw=reader.read(entry['base'],entry['size'],0,256)
            words=struct.unpack('<64I',raw)
            assert all(words[2*i]+words[2*i+1]==words[2*i+2] for i in range(31))
            assert words[-2]+words[-1]==entry['size']
            offset,size=words[20:22]
            if not 8<=size<=8192:raise ValueError('Section-10 read budget/structure mismatch')
            table=reader.read(entry['base'],entry['size'],offset,size)
            output[name]=dict(member=entry,header_hex=raw.hex(),section_index=10,offset=offset,size=size,hex=table.hex())
        output['game_bytes_read']=reader.bytes_read
        CACHE.write_text(json.dumps(output,indent=2),encoding='utf-8')
    finally:reader.f.close()


def parse_regions(table,section_offset,room_ids,allow_degenerate_nontransitions=False):
    typ,count=struct.unpack_from('<2I',table)
    if typ!=1 or not 1<=count<=64:raise ValueError('Unexpected table header')
    offsets=struct.unpack_from('<'+'I'*count,table,8)
    if offsets[0]!=8+count*4:raise ValueError('Unexpected record start')
    rows=[]
    for index,offset in enumerate(offsets):
        end=offsets[index+1] if index+1<count else len(table)
        if end-offset!=176:raise ValueError('Unexpected region stride')
        words=struct.unpack_from('<44i',table,offset)
        polygon=[[words[j],words[j+1]] for j in (2,4,6,8)]
        area=sum(polygon[i][0]*polygon[(i+1)%4][1]-polygon[(i+1)%4][0]*polygon[i][1] for i in range(4))
        degenerate = not area or words[10]>words[11]
        if degenerate and (not allow_degenerate_nontransitions or words[0] in (0,1,2)):
            raise ValueError('Invalid spatial region')
        row=dict(index=index,rdt_offset=section_offset+offset,size=176,
                 kind_raw=words[0],subtype_raw=words[1],polygon_xz=polygon,
                 vertical_interval=list(words[10:12]),field_0x30_raw=words[12],
                 target_field_raw=words[13],words=list(words),
                 layout_status='CONFIRMED',role_status='UNKNOWN',runtime_verified=False)
        if degenerate:row['spatial_status']='degenerate non-transition; retained raw only'


        target=f'040{words[13]:02d}00'
        if words[0] in (0,1) and target in room_ids:
            row.update(candidate_target_room=target,role_status='PROBABLE',
                       candidate_role='door_region' if words[0]==0 else 'transition_region',
                       target_variant_status='00 candidate; alternate resource variants unresolved')
        rows.append(row)
    return rows


def apply_transitions(scenario,cache,room_ids):
    regions={}
    for rid in ROOM_IDS:
        evidence=cache[f'r{rid}.rdt']
        rows=parse_regions(bytes.fromhex(evidence['hex']),evidence['offset'],room_ids)
        room=scenario['rooms'][rid]
        room['source_rdt']=evidence['member']
        room['transition_section']=dict(index=10,offset=evidence['offset'],size=evidence['size'],count=len(rows),record_stride=176,layout_status='CONFIRMED')
        room['transitions']=[r for r in rows if 'candidate_target_room' in r]
        room['doors']=[r for r in room['transitions'] if r['kind_raw']==0]
        room['interaction_region_candidates']=[r for r in rows if 'candidate_target_room' not in r]
        regions[rid]=rows
    links=candidate_connections(scenario)
    scenario['room_graph']=dict(status='PROBABLE',runtime_verified=False,connections=links)
    scenario['layout_validation']=dict(status='user_observed_match',date='2026-10-07',
        observation='User confirmed the displayed candidate map is correct; no room-ID or transition action trace supplied.',
        confirms_runtime_transition_behavior=False)
    scenario['limitations']=[
        'Three-room Near Zoo subset; 0400400 target geometry is not loaded.',
        'Transition polygons and reciprocal links are probable; activation/locks/direction/spawns remain unverified.',
        'Item records remain undecoded; empty item arrays mean unknown, not absent.',
        'Shared geometry also exists in r030; unique runtime scenario archive identity remains unproven.',
        'Ground planes extend beyond walls; not a navigation mask.'
    ]
    return dict(regions=regions,connections=links,source_read_bytes=cache['game_bytes_read'],
                method='three RDT headers and small section-10 tables; cached rebuild',runtime_verified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    if args.refresh or not CACHE.exists():probe()
    metadata=json.loads((ROOT/'derived/wild_things_identification.json').read_text())
    group=next(g for g in metadata['groups'] if g['archive']['name']=='r040.afs')
    room_ids={e['name'][1:-4] for e in group['members'] if e['name'].endswith('.rdt')}
    cache=json.loads(CACHE.read_text())
    path=ROOT/'derived/near_zoo_candidate_scenario.json'
    scenario=json.loads(path.read_text())
    result=apply_transitions(scenario,cache,room_ids)
    path.write_text(json.dumps(scenario,indent=2),encoding='utf-8')
    (ROOT/'derived/near_zoo_transition_tests.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for rid,rows in result['regions'].items():
        print(rid,'regions',len(rows),'transition candidates',[(r['index'],r['candidate_target_room']) for r in rows if 'candidate_target_room' in r])
    for link in result['connections']:
        print(link['source_room'],'->',link['target_room'],'reciprocal',link['reciprocal_candidate'],'gap',link['horizontal_gap'])
    print('Original bounded read:',result['source_read_bytes'],'bytes; cached rebuild reads no game bytes')


if __name__=='__main__':main()
