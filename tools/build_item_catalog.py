"""Parse cached, bounded Wild Things item probes; --refresh reads only five small members."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
from inspect_r020 import ROOT, SOURCE, Reader

PROBES = ROOT/'derived/wild_things_item_probes.json'
OUTPUT = ROOT/'derived/wild_things_items.json'
NAMES = ('item040.dat',)+tuple(f'item040{i}.tbl' for i in range(16,20))
DIFFICULTIES = ('EASY','NORMAL','HARD','VERY HARD')


def refresh():
    metadata=json.loads((ROOT/'derived/wild_things_identification.json').read_text())
    group=next(g for g in metadata['groups'] if g['archive']['name']=='r040.afs')
    entries={e['name']:e for e in group['members']}
    reader=Reader(SOURCE);out={}
    try:
        for name in NAMES:
            e=entries[name]
            if e['size']>16384:raise ValueError('Member exceeds bounded item read')
            out[name]=dict(member=e,hex=reader.read(e['base'],e['size'],0,e['size']).hex())
        out['bytes_read']=reader.bytes_read
        PROBES.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    finally:reader.f.close()


def category(flags, subtype):
    parts=[label for bit,label in ((1,'Weapon'),(2,'Ammo'),(4,'Recovery'),
                                  (8,'Utility'),(16,'File'),(64,'Personal')) if flags&bit]
    if subtype==2:parts.append('Key')
    if subtype in (4,8):parts.append('Magazine / loader')
    return ' + '.join(parts) or 'Other / unknown'


def parse(probes, names):
    b=bytes.fromhex(probes['item040.dat']['hex'])
    h=struct.unpack_from('<6I',b)
    sections=[dict(offset=h[i],size=h[i+1]) for i in (0,2,4)]
    if sections[0]['offset']!=24 or any(s['offset']+s['size']!=t['offset']
            for s,t in zip(sections,sections[1:])) or h[4]+h[5]!=len(b):
        raise ValueError('Noncontiguous item directory')
    first=struct.unpack_from('<8I',b,h[0]);typ,count,words,weights,defs,weight_start,extra,combo=first
    if typ!=3 or not 0<count<=256 or defs+24*count!=weight_start:
        raise ValueError('Unsupported descriptor span')
    if weight_start+4*count!=extra or extra+4*weights!=combo:
        raise ValueError('Unexpected auxiliary table spans')
    if combo+words*2>h[1]:raise ValueError('Combination table out of bounds')
    definitions=[];recipes=[]
    for i in range(count):
        off=h[0]+defs+i*24;row=b[off:off+24]
        item_id=struct.unpack_from('<H',row,18)[0]
        start=struct.unpack_from('<H',row,4)[0];n=row[6]
        if n and (start==65535 or start+n*3>words):raise ValueError('Invalid combination range')
        definitions.append(dict(index=i,member_offset=off,item_id=item_id,
            name=names.get(item_id,f'Unknown item {item_id:04X}'),category_flags=row[0],
            subtype_raw=row[1],category=category(row[0],row[1]),change_flags_raw=row[2],
            change_aux_raw=row[3],combination_word_index=start,combination_count=n,
            capacity_raw=struct.unpack_from('<H',row,8)[0],
            transform_item_id_raw=struct.unpack_from('<H',row,10)[0],
            menu_class_raw=row[16],personal_character_raw=row[17],raw_hex=row.hex(),
            structure_confidence='CONFIRMED',field_semantics='PROBABLE; see documentation'))
        for j in range(n):
            pos=h[0]+combo+(start+j*3)*2
            other,result,mode=struct.unpack_from('<3H',b,pos)
            recipes.append(dict(source_item_id=item_id,other_item_id=other,
                result_item_id=result,mode_raw=mode,member_offset=pos,
                mapping_confidence='PROBABLE',mode_meaning=None))
    second_type,n=struct.unpack_from('<2I',b,h[2])
    if second_type!=3 or h[3]!=8+n*36:raise ValueError('Unsupported placements')
    placements=[]
    for i in range(n):
        off=h[2]+8+i*36;row=struct.unpack_from('<2H3f2I3f',b,off)
        if not all(math.isfinite(x) for x in row[2:5]+row[7:10]):raise ValueError('Nonfinite coordinates')
        placements.append(dict(index=i,placement_id=row[1],room_field_raw=row[0],
            candidate_room_prefix=f'040{row[0]:02d}',room_assignment_confidence='PROBABLE',
            position=list(row[2:5]),alternate_position=list(row[7:10]),
            unknown_u32=list(row[5:7]),member_offset=off))
    if [p['placement_id'] for p in placements]!=list(range(1,n+1)):
        raise ValueError('Nonsequential placement IDs')
    distribution={};ids={d['item_id'] for d in definitions}
    for name,difficulty in zip(NAMES[1:],DIFFICULTIES):
        raw=bytes.fromhex(probes[name]['hex']);table_type,rows=struct.unpack_from('<2I',raw)
        if table_type!=4 or rows!=n or len(raw)!=8+rows*4:raise ValueError('Distribution mismatch')
        out=[]
        predicted_entry=0
        for i in range(rows):
            item_id,quantity,probability=struct.unpack_from('<HBB',raw,8+4*i)
            if item_id not in ids and item_id!=65535:raise ValueError('Unknown distribution ID')
            if probability>100:raise ValueError('Probability candidate out of range')
            if item_id!=65535:predicted_entry+=1
            out.append(dict(placement_id=placements[i]['placement_id'],item_id=item_id,
                predicted_runtime_entry=predicted_entry if item_id!=65535 else None,
                name=names.get(item_id,'Absent' if item_id==65535 else f'Unknown {item_id:04X}'),
                quantity=quantity,probability_raw=probability,absent_candidate=item_id==65535))
        distribution[difficulty]=dict(source_member=name,rows=out,
            active_candidates=sum(not r['absent_candidate'] for r in out),
            association_confidence='STRONGLY SUPPORTED offline compaction by skipping absent rows; live validation pending')
    return dict(scenario_group='040',source_member=probes['item040.dat']['member'],
        sections=sections,definition_header=list(first),definitions=definitions,
        category_counts=dict(Counter(d['category'] for d in definitions)),
        combination_candidates=recipes,placements=placements,distributions=distribution,
        trailing_sections_semantics='UNKNOWN',
        bytes_read_for_probes=probes['bytes_read'],original_files_modified=False,
        limitations=['Guide/field meanings are probable until runtime-correlated.',
            'Static placements are candidates, not proof of current spawned or collectible items.',
            'Room variants are unresolved; room prefix does not establish a unique geometry resource.',
            'Combination mode and context restrictions are unknown; recipes are not executable actions.',
            'Static placement IDs differ from predicted compacted offline runtime entry IDs.',
            'Predicted offline entries do not apply to multiplayer/randomized/dynamic allocation.'])


def spatial_checks(out):
    """Validate only cached geometry, preserving heights and room variants as candidates."""
    from r020_validation_viewer import floor_height
    scenario=json.loads((ROOT/'derived/wild_things_scenario.json').read_text())
    counts=Counter();records=[]
    for placement in out['placements']:
        p=dict(placement);hits=[]
        rooms=[(rid,r) for rid,r in scenario['rooms'].items()
               if rid.startswith(p['candidate_room_prefix'])]
        for rid,r in rooms:
            for anchor in ('position','alternate_position'):
                x,y,z=p[anchor]
                heights=[h for t in r['geometry']['ground_candidate']['triangles']
                         if (h:=floor_height(t['vertices'],x,z)) is not None]
                if heights:hits.append(dict(room=rid,anchor=anchor,
                    nearest_vertical_residual=min(abs(y-h) for h in heights)))
        p['floor_candidates']=hits;records.append(p)
        counts['has_room_prefix']+=bool(rooms);counts['xz_floor_hit']+=bool(hits)
        counts['height_within_5']+=any(h['nearest_vertical_residual']<=5 for h in hits)
    return dict(counts=dict(counts),placements=records,
                confidence='STRONGLY SUPPORTED spatial association; not runtime validation')


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--refresh',action='store_true');opts=args.parse_args()
    if opts.refresh:refresh()
    from training_dashboard import load_catalog
    out=parse(json.loads(PROBES.read_text()),load_catalog()['appearance'])
    OUTPUT.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if (ROOT/'derived/wild_things_scenario.json').exists():
        (ROOT/'derived/wild_things_item_spatial_checks.json').write_text(
            json.dumps(spatial_checks(out),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(len(out['definitions']),'definitions;',len(out['placements']),'placements;',
          len(out['combination_candidates']),'combination candidates')
    print(out['category_counts'])


if __name__=='__main__':main()
