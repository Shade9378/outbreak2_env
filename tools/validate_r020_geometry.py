"""Validate geometric hypotheses and item structures using cached probes."""
import json,struct,math
from inspect_r020 import ROOT,SOURCE,Reader

def main():
    p=json.loads((ROOT/'derived/r020_probes.json').read_text())
    q=json.loads((ROOT/'derived/r020_structure_probes.json').read_text())
    stats={}
    for name,hx in q['hits'].items():
        b=bytes.fromhex(hx); base=8+struct.unpack_from('<I',b,36)[0]
        residual=[]; lengths=[]; ny=[]; flags=set(); degenerates=0
        for off in range(base,len(b),56):
            flag=struct.unpack_from('<I',b,off)[0]; v=struct.unpack_from('<13f',b,off+4)
            vertices=[v[i:i+3] for i in (0,3,6)]; normal=v[9:12]; d=v[12]
            residual.extend(abs(sum(a*c for a,c in zip(vertex,normal))+d) for vertex in vertices)
            lengths.append(math.sqrt(sum(a*a for a in normal)));ny.append(normal[1]); flags.add(flag)
            a=[vertices[1][i]-vertices[0][i] for i in range(3)];c=[vertices[2][i]-vertices[0][i] for i in range(3)]
            cross=[a[1]*c[2]-a[2]*c[1],a[2]*c[0]-a[0]*c[2],a[0]*c[1]-a[1]*c[0]]
            if sum(x*x for x in cross)<1e-6: degenerates+=1
        stats[name]=dict(triangles=len(ny),max_plane_residual=max(residual),normal_length_min=min(lengths),normal_length_max=max(lengths),normal_y_min=min(ny),normal_y_max=max(ny),flags=sorted(flags),degenerate_count=degenerates)
        print(name,stats[name])
    b=bytes.fromhex(q['item']['item020.dat'])
    print('ITEM PLACEMENT section 2128:')
    for i in range(9):
        pos=2128+8+i*36; raw=b[pos:pos+36]
        print(i,'u16',struct.unpack('<18H',raw),'xyz',struct.unpack_from('<3f',raw,4),'tail',raw[16:].hex(' '))
    for name,s in q['second_sections'].items():
        b=bytes.fromhex(s['hex']); w=struct.unpack('<'+'I'*(len(b)//4),b)
        print('RDT scripts',name,'last64',b[-64:].hex(' '),'first script next64',b[64:128].hex(' '))
    r=Reader(SOURCE);e=p['small_members']['r020.evb']['member']
    b=r.read(e['base'],e['size'],0,e['size'])
    print('EVB header128',struct.unpack('<32I',b[:128]))
    print('EVB 128:224',b[128:224].hex(' '))
    print('EVB tail96',b[-96:].hex(' '))
    (ROOT/'derived/r020_validation.json').write_text(json.dumps({'hits':stats,'evb_hex':b.hex(),'additional_game_bytes_read':r.bytes_read},indent=2))
    r.f.close()

if __name__=='__main__':main()
