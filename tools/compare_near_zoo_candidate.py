"""Compare candidate walls with the existing calibration; no fitted transform.

Four identified small wall meshes are cached; refresh-by-missing-cache <42 KiB.
Figure needs Pillow. Existing transition evidence is preserved on rebuild.
"""
import hashlib
import json
from inspect_r020 import ROOT, SOURCE, Reader
from build_r020_scenario import hits


def main():
    metadata=json.loads((ROOT/'derived/wild_things_identification.json').read_text())
    candidates=json.loads((ROOT/'derived/wild_things_candidate_tests.json').read_text())
    reader=Reader(SOURCE);walls=[]
    cache_path=ROOT/'derived/near_zoo_wall_comparison.json'
    cached=json.loads(cache_path.read_text())['walls'] if cache_path.exists() else []
    try:
        for archive,name in [('r040.afs','w0400300.bin'),('r030.afs','w0300100.bin'),('r040.afs','w0400100.bin'),('r040.afs','w0400200.bin')]:
            previous=next((w for w in cached if w['archive']==archive and w['member']['name']==name),None)
            if previous:
                walls.append(previous);continue
            group=next(g for g in metadata['groups'] if g['archive']['name']==archive)
            entry=next(e for e in group['members'] if e['name']==name)
            if entry['size']>12000:raise RuntimeError('Wall read budget exceeded')
            raw=reader.read(entry['base'],entry['size'],0,entry['size'])
            mesh=hits(raw.hex())
            walls.append(dict(archive=archive,member=entry,sha256=hashlib.sha256(raw).hexdigest(),mesh=mesh))
        result=dict(walls=walls,game_bytes_read_this_run=reader.bytes_read,evidence_member_bytes=sum(w['member']['size'] for w in walls),
                    byte_identical_wall_meshes=walls[0]['sha256']==walls[1]['sha256'],
                    status='Near Zoo spatial match; scenario resource-group identity remains PROBABLE')
        (ROOT/'derived/near_zoo_wall_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    finally:reader.f.close()
    from PIL import Image,ImageDraw
    reference=Image.open(ROOT/'data/maps/1_wild_things/1_near_zoo.png').convert('RGB')
    width,height=reference.size
    figure=Image.new('RGB',(width*2+60,height+100),'#ffffff');draw=ImageDraw.Draw(figure)
    figure.paste(reference,(10,65))
    right=width+40
    panel=Image.new('RGB',(width,height),'#111820');panel_draw=ImageDraw.Draw(panel)
    calibration=json.loads((ROOT/'data/calibrations/1_wild_things/near_zoo_calibration.json').read_text())
    def plot_position(p):
        a,b=p[0],p[2]
        row=sum(x*y for x,y in zip(calibration['row_coeff'],(a,b,1)))
        col=sum(x*y for x,y in zip(calibration['col_coeff'],(a,b,1)))
        return (col+.5)*width/64,(row+.5)*height/64
    ground=next(r for r in candidates['candidates'] if r['member']['name']=='g0400300.bin')['mesh']

    for tri in ground['triangles']:
        panel_draw.polygon([plot_position(p) for p in tri['vertices']],fill='#203449',outline='#38516b')
    colors={'w0400300.bin':'#e8df95','w0400100.bin':'#ff9988','w0400200.bin':'#99ddaa'}
    for wall in walls:
        if wall['archive']!='r040.afs':continue
        for tri in wall['mesh']['triangles']:
            pts=[plot_position(p) for p in tri['vertices']]
            panel_draw.line(pts+[pts[0]],fill=colors[wall['member']['name']],width=2)
    for i,p in enumerate(calibration['points_used']):
        x,y=plot_position([p['pos_a'],0,p['pos_b']])
        panel_draw.ellipse((x-4,y-4,x+4,y+4),fill='#44ccff')
        panel_draw.text((x+5,y-8),str(i+1),fill='#ffffff')
    figure.paste(panel,(right,65))
    draw.text((10,12),'Reference: Near Zoo',fill='#172b3a')
    draw.text((right,12),'r040 0300/0100/0200: extracted geometry',fill='#172b3a')
    draw.text((10,35),'Existing calibration applied unchanged; no new fitting. Blue dots: 13 recorded runtime positions.',fill='#172b3a')
    draw.text((10,height+78),'Walls: 0300 yellow / 0100 coral / 0200 green. Coarse ground is not a traversability mask.',fill='#172b3a')
    output=ROOT/'derived/near_zoo_candidate_comparison.png';figure.save(output)
    print('Walls identical:',result['byte_identical_wall_meshes'],'wall triangles',len(walls[0]['mesh']['triangles']),'new bytes',reader.bytes_read)
    rooms={}
    for suffix in ('0100','0200','0300'):
        rid='040'+suffix
        mesh=next(r for r in candidates['candidates'] if r['member']['name']==f'g{rid}.bin')['mesh']
        wall=next(w for w in walls if w['member']['name']==f'w{rid}.bin')['mesh']
        rooms[rid]=dict(display_name=None,identity_status='PROBABLE',geometry=dict(ground_candidate=mesh,wall_candidate=wall),volumes=[],transitions=[],items=[],doors=[],objects=None)
    scenario=dict(
        scenario_group='040',scenario_name='Wild Things candidate: Near Zoo resource subset',
        readiness='spatially_supported_runtime_identity_unverified',rooms=rooms,
        limitations=['Only three candidate resources; not the complete Zoo map.',
                     'No transition/item records decoded. Empty overlays mean unknown, not absent.',
                     'Shared geometry also exists in r030; scenario identity remains probable.',
                     'Ground planes extend outside wall outlines; not a navigation mask.']
    )

    transition_cache=ROOT/'derived/near_zoo_transition_probes.json'
    if transition_cache.exists():
        from add_near_zoo_transitions import apply_transitions
        group=next(g for g in metadata['groups'] if g['archive']['name']=='r040.afs')
        room_ids={e['name'][1:-4] for e in group['members'] if e['name'].endswith('.rdt')}
        apply_transitions(scenario,json.loads(transition_cache.read_text()),room_ids)
    (ROOT/'derived/near_zoo_candidate_scenario.json').write_text(json.dumps(scenario,indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':main()
