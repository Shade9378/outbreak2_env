"""Export a combined raw-coordinate map and candidate connection evidence."""
import html
import json
from pathlib import Path
from r020_map_connections import ROOM_COLORS, candidate_connections, height_range

ROOT = Path(__file__).resolve().parents[1]


def main():
    scenario = json.loads((ROOT / 'derived/r020_scenario.json').read_text(encoding='utf-8'))
    links = candidate_connections(scenario)
    points = [p for r in scenario['rooms'].values() for m in r['geometry'].values()
              for t in m['triangles'] for p in t['vertices']]
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    zmin, zmax = min(p[2] for p in points), max(p[2] for p in points)
    scale = min(860 / (xmax-xmin), 680 / (zmax-zmin))
    def xy(x, z): return 40+(x-xmin)*scale, 810-(z-zmin)*scale
    def polygon(vertices, style):
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x,y in (xy(p[0],p[2]) for p in vertices))
        parts.append(f'<polygon points="{coords}" {style}/>')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="950" viewBox="0 0 1280 950">',
             '<rect width="1280" height="950" fill="#f5f8fc"/>',
             '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#203347}</style>',
             '<text x="30" y="35" font-size="25">r020 — combined candidate map</text>',
             '<text x="30" y="62" font-size="15">Original coordinates; no translation/rotation of rooms. All heights projected onto components 0/2.</text>',
             '<text x="30" y="86" font-size="15">Dashed links connect paired transition candidates. They are not paths; room/gameplay meanings remain unverified.</text>']
    for i,(rid,room) in enumerate(scenario['rooms'].items()):
        color = ROOM_COLORS[i % len(ROOM_COLORS)]
        parts.append(f'<g><title>{html.escape(rid)}</title>')
        for tri in room['geometry']['ground_candidate']['triangles']:
            polygon(tri['vertices'], f'fill="{color}" fill-opacity="0.20" stroke="{color}" stroke-width="0.5"')
        for tri in room['geometry']['wall_candidate']['triangles']:
            polygon(tri['vertices'], 'fill="none" stroke="#687480" stroke-opacity="0.35" stroke-width="0.6"')
        for region in room['transitions']:
            polygon([[x,0,z] for x,z in region['polygon_xz']], 'fill="none" stroke="#c43630" stroke-width="2"')
        for item in room['items']:
            x,y=xy(item['position'][0],item['position'][2])
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#007f79"><title>{rid}: item placement {item["placement_id"]}</title></circle>')
        parts.append('</g>')
    for link in links:
        if link['target_center_xz'] is None: continue
        x1,y1=xy(*link['source_center_xz']);x2,y2=xy(*link['target_center_xz'])
        label=f'{link["source_room"]} T{link["source_transition_index"]} ↔ {link["target_room"]} T{link["target_transition_index"]}; gap {link["horizontal_gap"]} units; unverified'
        parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#111827" stroke-width="3" stroke-dasharray="5 4"><title>{html.escape(label)}</title></line>')
    ids=list(scenario['rooms']);nodes={rid:(945,160+i*60) for i,rid in enumerate(ids)}
    parts.append('<text x="925" y="125" font-size="18">Candidate adjacency</text>')
    for link in links:
        if link['target_room'] not in nodes:continue
        x1,y1=nodes[link['source_room']];x2,y2=nodes[link['target_room']]
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#555" stroke-dasharray="4 3"/>')
    for i,rid in enumerate(ids):
        x,y=nodes[rid];color=ROOM_COLORS[i%len(ROOM_COLORS)];lo,hi=height_range(scenario['rooms'][rid])
        parts.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/><text x="{x+20}" y="{y+5}" font-size="16">{rid}</text><text x="{x+20}" y="{y+23}" font-size="12">ground y={lo:.1f}…{hi:.1f}</text>')
    parts.append('<text x="925" y="545" font-size="15">Reciprocal transition gaps (XZ)</text>')
    for i,link in enumerate(links):
        gap='unknown' if link['horizontal_gap'] is None else f'{link["horizontal_gap"]:g}'
        parts.append(f'<text x="925" y="{575+i*26}" font-size="13">{link["source_room"]} ↔ {link["target_room"]}: {gap}</text>')
    parts.extend(['<text x="30" y="885" font-size="15">Colored ground = room resource families; gray = wall/ceiling projection; red = transition candidates; teal = item candidates.</text>',
                  '<text x="30" y="911" font-size="15">Overlap can represent stacked floors or shared resources. This is not a verified navigation mesh.</text>', '</svg>'])
    output=ROOT/'derived/r020_connected_map.svg'
    output.write_text('\n'.join(parts),encoding='utf-8')
    (ROOT/'derived/r020_connections.json').write_text(json.dumps(dict(
        scenario_group='020',coordinate_transform='identity; original static coordinates',
        connections=links,runtime_verified=False,
        room_ground_height_ranges={rid:list(height_range(r)) for rid,r in scenario['rooms'].items()},
        limitation='Candidate adjacency only. No fabricated connecting geometry or runtime room identities.'
    ),indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':main()
