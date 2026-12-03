"""Render a dependency-free SVG overview from derived geometry only."""
import json,html
from inspect_r020 import ROOT

def main():
    d=json.loads((ROOT/'derived/r020_scenario.json').read_text())
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1040" viewBox="0 0 1200 1040">', '<rect width="1200" height="1040" fill="#f7fafc"/>', '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#172b3a}</style>', '<text x="24" y="32" font-size="24">r020 — static spatial reconstruction</text>', '<text x="24" y="57" font-size="14">Ground: blue; wall projections: gray; probable door regions: red; other transitions: orange; items: teal.</text>', '<text x="24" y="78" font-size="14">Shared scale; horizontal component 0 → right, component 2 → up. Multiple heights overlap. Gameplay activation unverified.</text>']
    for k,(rid,room) in enumerate(d['rooms'].items()):
        ox=20+(k%3)*395;oy=105+(k//3)*435
        parts.append(f'<rect x="{ox}" y="{oy}" width="380" height="418" rx="8" fill="white" stroke="#c8d5dd"/>')
        parts.append(f'<text x="{ox+14}" y="{oy+26}" font-size="19">{rid}</text>')
        def xy(p):return ox+22+(p[0]-7000)*0.072,oy+365-(p[2]-11000)*0.072
        def polygon(v,style):
            pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in map(xy,v))
            parts.append(f'<polygon points="{pts}" {style}/>')
        for t in room['geometry']['ground_candidate']['triangles']:
            h=sum(p[1] for p in t['vertices'])/3;light=max(30,min(85,80-h*0.02))
            polygon(t['vertices'],f'fill="hsl(207,65%,{light}%)" fill-opacity="0.65" stroke="#376b91" stroke-width="0.35"')
        for t in room['geometry']['wall_candidate']['triangles']:
            polygon(t['vertices'],'fill="none" stroke="#677784" stroke-opacity="0.45" stroke-width="0.55"')
        for r in room['transitions']:
            v=[[x,r['vertical_interval'][0],z] for x,z in r['polygon_xz']];color='#cf3535' if r['kind_raw']==0 else '#d87817'
            polygon(v,f'fill="{color}" fill-opacity="0.35" stroke="{color}" stroke-width="1.3"')
            cx=sum(p[0] for p in v)/4;cz=sum(p[2] for p in v)/4;x,y=xy([cx,0,cz]);target=r['candidate_target_room'][3:5]
            parts.append(f'<text x="{x+5:.2f}" y="{y-4:.2f}" font-size="11" fill="{color}">→{target}</text>')
        for item in room['items']:
            x,y=xy(item['position']);label=item['placement_id']
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="#006e65" stroke="white"/><text x="{x+5:.2f}" y="{y-4:.2f}" font-size="11">I{label}</text>')
        g=len(room['geometry']['ground_candidate']['triangles']);w=len(room['geometry']['wall_candidate']['triangles'])
        parts.append(f'<text x="{ox+14}" y="{oy+399}" font-size="12">{g} ground / {w} wall triangles · {len(room["items"])} item candidates</text>')
    parts.append('<text x="24" y="1005" font-size="17">Probable graph: 01 ↔ 02 ↔ 05 ↔ 11 ↔ 13 ↔ 14</text></svg>')
    out=ROOT/'derived/r020_map.svg';out.write_text('\n'.join(parts),encoding='utf-8');print(out)

if __name__=='__main__':main()
