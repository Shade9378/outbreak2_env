"""Build a conservative static model from bounded r020 probes.

Usage: python tools/build_r020_scenario.py [--refresh]
--refresh reruns the bounded read-only probes; default uses cached evidence.
Unknown room transitions and gameplay meanings remain null/UNKNOWN.
"""
import argparse,csv,json,math,struct,sys
from inspect_r020 import ROOT

def hits(hx):
    b=bytes.fromhex(hx);h=struct.unpack_from('<10I',b)
    assert b[:4]==b'HITS' and h[1]==len(b)
    nx,nz=h[4:6];table=8+h[8];base=8+h[9]
    assert table+nx*nz*4<=base<=len(b) and (len(b)-base)%56==0
    tris=[]
    for k,off in enumerate(range(base,len(b),56)):
        flags=struct.unpack_from('<I',b,off)[0];v=struct.unpack_from('<13f',b,off+4)
        assert all(math.isfinite(x) for x in v)
        xyz=[list(v[i:i+3]) for i in (0,3,6)];normal=list(v[9:12]);d=v[12]
        assert abs(math.sqrt(sum(x*x for x in normal))-1)<1e-5
        assert max(abs(sum(a*c for a,c in zip(p,normal))+d) for p in xyz)<0.01
        tris.append(dict(index=k,member_offset=off,vertices=xyz,normal=normal,plane_d=d,flags_raw=flags))
    cells=[]
    for i,off in enumerate(struct.unpack_from('<'+'I'*(nx*nz),b,table)):
        pos=8+off;refs=[]
        while pos<base:
            word=struct.unpack_from('<I',b,pos)[0];pos+=4
            if word==0xffffffff:break
            assert word%56==0 and word//56<len(tris)
            refs.append(word//56)
        else:raise ValueError('Missing cell sentinel')
        cells.append(dict(linear_index=i,triangle_indices=refs))
    scores={}
    for order in ('x_fast','z_fast'):
        good=total=0
        for cell in cells:
            i=cell['linear_index'];ix,iz=(i%nx,i//nx) if order=='x_fast' else (i//nz,i%nz)
            x0=h[6]+ix*h[2];z0=h[7]+iz*h[3]
            for t in cell['triangle_indices']:
                vv=tris[t]['vertices'];xs=[p[0] for p in vv];zs=[p[2] for p in vv]
                total+=1
                good+=min(xs)<=x0+h[2]+0.1 and max(xs)>=x0-0.1 and min(zs)<=z0+h[3]+0.1 and max(zs)>=z0-0.1
        scores[order]={'bbox_intersection_matches':good,'references':total}
    return dict(format='HITS',layout_status='CONFIRMED',role_status='PROBABLE',grid=dict(cell_size=[h[2],h[3]],dimensions=[nx,nz],origin_xz=[h[6],h[7]],order='z_fast',order_status='PROBABLE',order_hypothesis_scores=scores,cells=cells),triangles=tris)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--refresh',action='store_true');args=ap.parse_args()
    if args.refresh:
        sys.path.insert(0,str(ROOT))
        from tests.investigations import r020_correlations,r020_transitions
        import inspect_r020,probe_r020_structures,validate_r020_geometry,probe_r020_scripts_cached,probe_r020_tail_headers,probe_r020_tail_records
        for m in (inspect_r020,probe_r020_structures,validate_r020_geometry,r020_correlations,probe_r020_scripts_cached,probe_r020_tail_headers,probe_r020_tail_records,r020_transitions):m.main()
    p=json.loads((ROOT/'derived/r020_probes.json').read_text());q=json.loads((ROOT/'derived/r020_structure_probes.json').read_text())
    corr=json.loads((ROOT/'derived/r020_correlations.json').read_text())
    tr=json.loads((ROOT/'derived/r020_transition_tests.json').read_text())
    tail=json.loads((ROOT/'derived/r020_tail_headers.json').read_text());tail_records=json.loads((ROOT/'derived/r020_tail_records.json').read_text())
    scenario=dict(scenario_group='020',scenario_name=None,readiness='partially_useful',coordinate_system=dict(components=['component_0','vertical_candidate','component_2'],axis_status='PROBABLE',runtime_mapping='UNKNOWN',units='UNKNOWN'),rooms={},room_graph=dict(status='PROBABLE',directed_edges=tr['candidate_edges'],runtime_verified=False),limitations=['Collision activation/flags and player clearance are unvalidated.','Room transitions and door regions are probable, not runtime verified.','Item names/activation and object placement remain unknown.','Geometric adjacency alone does not prove a gameplay transition.'],evidence=dict(game_bytes_read=p['bytes_read']+q['bytes_read']+1404+tail['bytes_read']+tail_records['bytes_read'],original_files_modified=False))
    for name,room in p['rooms'].items():
        rid=name[1:-4];h=room['header_words'];sections=[dict(index=i,offset=h[i*2],size=h[i*2+1],layout_status='CONFIRMED',role='UNKNOWN') for i in range(32)]
        for i in range(31):assert sections[i]['offset']+sections[i]['size']==sections[i+1]['offset']
        assert sections[-1]['offset']+sections[-1]['size']==room['member']['size']
        assert all(x['offset']+x['size']<=room['member']['size'] for x in sections)
        volumes=[]
        for rec in room['records']:
            b=bytes.fromhex(rec['hex']);corners=[list(struct.unpack_from('<3i',b,0x24+i*12)) for i in range(8)]
            assert all(corners[i][0::2]==corners[i+4][0::2] for i in range(4))
            volumes.append(dict(index=rec['index'],rdt_offset=rec['offset'],size=rec['size'],layout_status='CONFIRMED',spatial_status='PROBABLE',semantic_role='UNKNOWN',corners=corners,header_u32=rec['words'][:7],float_parameters=list(struct.unpack_from('<2f',b,0x1c)),additional_i32_triples=[list(struct.unpack_from('<3i',b,0x84+i*12)) for i in range(8)],tail_u32=rec['words'][56:]))
        meshes={}
        for prefix,role in (('g','ground_candidate'),('w','wall_candidate')):
            mesh=hits(q['hits'][prefix+rid+'.bin']);mesh['source_member']=prefix+rid+'.bin';mesh['role']=role;meshes[role]=mesh
            print(rid,role,len(mesh['triangles']),'grid tests',mesh['grid']['order_hypothesis_scores'])
        room_items=[]
        for it in corr['items']:
            if int(rid[3:5])!=it['room_field']:continue
            room_items.append(dict(placement_id=it['placement_id'],member='item020.dat',member_offset=2136+it['index']*36,layout_status='CONFIRMED',role_status='PROBABLE',room_assignment_status='PROBABLE',position=it['xyz'],item_type=None,floor_matches=it['floor_matches']))
        regions=tr['regions'][rid]
        for region in regions:
            region['layout_status']='CONFIRMED';region['role_status']='PROBABLE' if 'candidate_target_room' in region else 'UNKNOWN'
        transitions=[r for r in regions if 'candidate_target_room' in r]
        door_candidates=[r for r in transitions if r['kind_raw']==0]
        scenario['rooms'][rid]=dict(display_name=None,identity_status='CONFIRMED',source_rdt=room['member'],sections=sections,geometry=meshes,volumes=volumes,items=room_items,doors=door_candidates,transitions=transitions,interaction_region_candidates=[r for r in regions if 'candidate_target_room' not in r],objects=None)
    b=bytes.fromhex(q['item']['item020.dat'])
    scenario['item_metadata']=dict(definitions_layout_status='CONFIRMED',definitions_semantics='UNKNOWN',definitions=[dict(index=i,member_offset=56+i*24,raw_u16=list(struct.unpack_from('<12H',b,56+i*24))) for i in range(53)],variant_tables={})
    for name,d in p['small_members'].items():
        if name.endswith('.tbl'):
            raw=bytes.fromhex(d['prefix_hex']);typ,count=struct.unpack_from('<2I',raw);stride=(len(raw)-8)//count
            assert count==9 and stride in (4,12) and len(raw)==8+count*stride
            scenario['item_metadata']['variant_tables'][name]=dict(header_type_raw=typ,count=count,stride=stride,role_status='UNKNOWN',records=[raw[8+i*stride:8+(i+1)*stride].hex() for i in range(count)])
    out=ROOT/'derived/r020_scenario.json';out.write_text(json.dumps(scenario,indent=2,allow_nan=False))
    with (ROOT/'derived/r020_items.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['room_id','placement_id','x_candidate','vertical_candidate','z_candidate','item_type','confidence'])
        for rid,room in scenario['rooms'].items():
            for item in room['items']:w.writerow([rid,item['placement_id'],*item['position'],'UNKNOWN','PROBABLE'])
    print('Wrote',out,'rooms',len(scenario['rooms']),'items',sum(len(r['items']) for r in scenario['rooms'].values()))

if __name__=='__main__':main()
