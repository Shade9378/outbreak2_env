"""Bounded read-only probes; archive payloads are never extracted wholesale."""
import argparse, json, struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'game_iso/Resident Evil - Outbreak - File 2 (USA)/netbio00.dat'

class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.cache = {}
        self.bytes_read = 0
    def read(self, base, size, off, n):
        if off < 0 or n < 0 or off+n > size:
            raise ValueError('Out-of-bounds read')
        key = (base+off, n)
        if key not in self.cache:
            self.f.seek(base+off)
            b = self.f.read(n)
            if len(b) != n: raise ValueError('Short read')
            self.cache[key] = b
            self.bytes_read += n
        return self.cache[key]
    def afs(self, base, size):
        magic, count = struct.unpack('<4sI', self.read(base,size,0,8))
        if magic != b'AFS\0' or count > 10000: raise ValueError('Invalid AFS')
        table = self.read(base,size,8,count*8+8)
        no, ns = struct.unpack_from('<II', table, count*8)
        if ns < count*48: raise ValueError('Missing name table')
        names = self.read(base,size,no,count*48)
        out = []
        for i in range(count):
            off, length = struct.unpack_from('<II',table,i*8)
            if off+length > size: raise ValueError('Invalid member bounds')
            name = names[i*48:i*48+32].split(b'\0')[0].decode('ascii')
            meta_size = struct.unpack_from('<I',names,i*48+44)[0]
            if meta_size != length: raise ValueError('Metadata size mismatch')
            out.append(dict(index=i,name=name,offset=off,size=length,base=base+off))
        return out

def main():
    r = Reader(SOURCE)
    outer = r.afs(0,SOURCE.stat().st_size)
    group = next(x for x in outer if x['name']=='r020.afs')
    entries = r.afs(group['base'],group['size'])
    probes = {'members': entries, 'rooms': {}, 'small_members': {}}
    for e in entries:
        name = e['name']
        if name.endswith('.rdt'):
            h = r.read(e['base'],e['size'],0,256)
            words = struct.unpack('<64I',h)
            sb = words[0]
            sh = r.read(e['base'],e['size'],sb,8)
            typ,count = struct.unpack('<II',sh)
            if count > 1000: raise ValueError('Unexpected section count')
            offsets = struct.unpack('<'+'I'*count,r.read(e['base'],e['size'],sb+8,count*4))
            records = []
            for i, off in enumerate(offsets):
                end = offsets[i+1] if i+1<count else words[2]-sb
                if end <= off or end-off > 4096: raise ValueError('Unexpected record span')
                raw = r.read(e['base'],e['size'],sb+off,end-off)
                records.append(dict(index=i,offset=sb+off,size=len(raw),hex=raw.hex(),words=list(struct.unpack('<'+'I'*(len(raw)//4),raw))))
            probes['rooms'][name] = dict(member=e,header_words=list(words),section_type=typ,section_count=count,records=records)
        elif name in ('item020.dat','r020.evb','r020.bin','r020u.bin','sii_020.itt','r020.sgl') or name.endswith('.tbl') or name.startswith(('e020','g020','w020')):
            n = min(e['size'],256)
            raw = r.read(e['base'],e['size'],0,n)
            probes['small_members'][name] = dict(member=e,prefix_hex=raw.hex())
    probes['bytes_read'] = r.bytes_read
    out = ROOT/'derived/r020_probes.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(probes,indent=2))
    for name,room in probes['rooms'].items():
        print(name, 'header16',room['header_words'][:16], 'records',room['section_count'], 'sizes',sorted(set(x['size'] for x in room['records'])))
        for rec in room['records'][:2]:
            print(' record',rec['index'],'words',rec['words'])
    print('Small member prefixes:')
    for name,data in probes['small_members'].items():
        print(name,data['member']['size'],data['prefix_hex'][:128])
    print('Bytes read',r.bytes_read)
    r.f.close()

if __name__ == '__main__': main()
