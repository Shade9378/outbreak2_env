"""Test opcode/argument framing in bounded, already cached script regions."""
import json,struct
from inspect_r020 import ROOT

def decode(b,start,end):
    pos=start;out=[]
    while pos<end:
        if pos+4>end:return out,pos,'short word'
        word=struct.unpack_from('<I',b,pos)[0];argc=word>>24
        if argc>16 or pos+4+argc*4>end:return out,pos,'invalid argc or boundary'
        args=struct.unpack_from('<'+'I'*argc,b,pos+4)
        out.append({'offset':pos,'opcode':word&0xffffff,'argc':argc,'args':args})
        pos+=4+argc*4
    return out,pos,'exact end'

def main():
    q=json.loads((ROOT/'derived/r020_structure_probes.json').read_text())
    v=json.loads((ROOT/'derived/r020_validation.json').read_text());out={}
    for name,s in q['second_sections'].items():
        b=bytes.fromhex(s['hex']);boundary=struct.unpack_from('<I',b)[0]
        ops,end,status=decode(b,64,boundary)
        print(name,'ops',len(ops),'end',end,'boundary',boundary,'status',status)
        print(' markers',[(hex(x['offset']),hex(x['opcode']),x['args']) for x in ops if x['opcode'] in (0x12,0x13,0x40)])
        out[name]={'opcodes':ops,'end':end,'boundary':boundary,'status':status,'semantics':'UNKNOWN'}
    b=bytes.fromhex(v['evb_hex']);start=struct.unpack_from('<I',b)[0];end=struct.unpack_from('<I',b,8)[0]
    ops,pos,status=decode(b,start,end)
    print('EVB',len(ops),'end',pos,'boundary',end,'status',status)
    print('EVB all',[(hex(x['offset']),hex(x['opcode']),x['args']) for x in ops])
    out['r020.evb']={'opcodes':ops,'end':pos,'boundary':end,'status':status,'semantics':'UNKNOWN'}
    (ROOT/'derived/r020_script_framing.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':main()
