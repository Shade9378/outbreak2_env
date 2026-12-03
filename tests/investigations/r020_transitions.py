"""Test reciprocal room targets in cached 176-byte region records."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import json,struct
from inspect_r020 import ROOT
from tests.investigations.r020_correlations import height_at

def main():
    p=json.loads((ROOT/'derived/r020_probes.json').read_text());q=json.loads((ROOT/'derived/r020_structure_probes.json').read_text());t=json.loads((ROOT/'derived/r020_tail_records.json').read_text());out={'regions':{},'candidate_edges':[]}
    for name,d in p['rooms'].items():
        rid=name[1:-4];s=t[name]['10'];b=bytes.fromhex(s['hex']);typ,count=struct.unpack_from('<2I',b);assert typ==1
        offsets=struct.unpack_from('<'+'I'*count,b,8);rows=[]
        for i,off in enumerate(offsets):
            end=offsets[i+1] if i+1<count else len(b);assert end-off==176
            w=struct.unpack_from('<44i',b,off);region=dict(index=i,rdt_offset=s['offset']+off,kind_raw=w[0],subtype_raw=w[1],polygon_xz=[[w[j],w[j+1]] for j in (2,4,6,8)],vertical_interval=list(w[10:12]),field_0x30_raw=w[12],target_field_raw=w[13],words=list(w))
            if w[0] in (0,1) and f'020{w[13]:02d}00' in [n[1:-4] for n in p['rooms']]:
                target=f'020{w[13]:02d}00';region['candidate_target_room']=target
                edge=dict(source=rid,target=target,record_index=i,kind=w[0],subtype=w[1],rdt_offset=region['rdt_offset'])
                if w[0]==1:
                    xyz=struct.unpack_from('<3f',b,off+0x3c);copy=struct.unpack_from('<3f',b,off+0x4c)
                    g=bytes.fromhex(q['hits']['g'+target+'.bin']);base=8+struct.unpack_from('<I',g,36)[0];matches=[]
                    for k,pos in enumerate(range(base,len(g),56)):
                        f=struct.unpack_from('<9f',g,pos+4);y=height_at([f[j:j+3] for j in (0,3,6)],xyz[0],xyz[2])
                        if y is not None:matches.append(dict(triangle=k,vertical_delta=xyz[1]-y))

                    region['candidate_transition_anchor']=xyz;region['position_copy']=copy;region['target_floor_matches']=matches;edge['target_floor_matches']=matches
                out['candidate_edges'].append(edge)
            rows.append(region)
            print(rid,i,'kind/sub',w[:2],'field30',w[12],'target34',w[13],'region',region['polygon_xz'],'vertical',w[10:12],'pos',region.get('candidate_transition_anchor'),'floor',region.get('target_floor_matches'))
        out['regions'][rid]=rows
    for edge in out['candidate_edges']:
        edge['reciprocal_candidates']=[e['record_index'] for e in out['candidate_edges'] if e['source']==edge['target'] and e['target']==edge['source']]
    print('Candidate edges',[(e['source'],e['target'],e['kind'],e['reciprocal_candidates']) for e in out['candidate_edges']])
    (ROOT/'derived/r020_transition_tests.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
