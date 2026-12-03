"""Disable scripted collectible triggers while preserving one exact file payload."""
from src.environment.pcsx2_backend import Field


class RegionSnapshotChanged(RuntimeError):
    pass


class DocumentWhitelist:
    def __init__(self,client,write_byte):
        self.client=client;self.write_byte=write_byte;self.key=None;self.nodes=[];self.links=[];self.audit=[]

    def read(self):
        for _ in range(3):
            try:return self._read_once()
            except RegionSnapshotChanged:self.key=None;self.nodes=[];self.links=[]
        raise RuntimeError('Interaction-region snapshot did not stabilize after three attempts')

    def _read_once(self):
        header_fields=[Field('head',0x3D1B60,'u32'),Field('tail',0x3D1B58,'u32'),
            Field('scenario',0x30095A,'u16'),Field('room',0x30095C,'u16')]
        header=self.client.read(header_fields)
        if header['scenario']!=40:raise RuntimeError('Document whitelist only supports Wild Things')
        key=(header['head'],header['tail'],header['room'])
        if key==self.key and self.links:
            fields=[]
            for index,(address,_,_) in enumerate(self.links):
                fields.extend([Field(f'{index}_next',address+0x28,'u32'),Field(f'{index}_kind',address+0x30,'u8')])
            current=self.client.read(fields)
            if any((current[f'{index}_next'],current[f'{index}_kind'])!=(next_address,kind)
                    for index,(_,next_address,kind) in enumerate(self.links)):
                self.key=None
        if key!=self.key:
            nodes=[];links=[];seen=set();address=header['head']
            while address:
                if address in seen or len(seen)>=128 or address%16 or not 0x10000<=address<=0x2000000-0xC0:
                    raise RuntimeError('Invalid interaction-region list')
                seen.add(address)
                row=self.client.read([Field('next',address+0x28,'u32'),Field('kind',address+0x30,'u8')])
                links.append((address,row['next'],row['kind']))
                if row['kind']==5:nodes.append(address)
                address=row['next']
            self.nodes=nodes;self.links=links;self.key=key
        if not self.nodes:
            if self.client.read(header_fields)!=header:raise RegionSnapshotChanged('Interaction-region header changed')
            return header,[]
        fields=[]
        for index,address in enumerate(self.nodes):
            for name,offset,kind in [('kind',0x30,'u8'),('enabled',0x3C,'u8'),('id',0x40,'u32'),
                    ('message',0x50,'u16'),('payload',0x52,'u16')]:
                fields.append(Field(f'{index}_{name}',address+offset,kind))
        values=self.client.read(fields);rows=[]
        if self.client.read(header_fields)!=header:raise RegionSnapshotChanged('Interaction-region header changed')
        for index,address in enumerate(self.nodes):
            row={name:values[f'{index}_{name}'] for name in ('kind','enabled','id','message','payload')}
            if row['kind']!=5:raise RegionSnapshotChanged('Interaction-region identity changed')
            if row['payload']!=0xFFFF:rows.append(dict(address=address,**row))
        return header,rows

    def apply(self):
        header,rows=self.read();changed=[]
        for row in rows:
            if row['payload']==2 or not row['enabled']:continue
            check=self.client.read([Field('kind',row['address']+0x30,'u8'),
                Field('payload',row['address']+0x52,'u16')])
            if check!={'kind':5,'payload':row['payload']}:raise RuntimeError('File trigger changed before write')
            self.write_byte(row['address']+0x3C,0)
            if self.client.read([Field('enabled',row['address']+0x3C,'u8')])['enabled']:
                raise RuntimeError('File trigger disable readback failed')
            changed.append(dict(address=row['address'],payload=row['payload'],region_id=row['id']))
        self.audit=(self.audit+changed)[-16:]
        return dict(room=header['room'],preserved_payload=2,
            notebook_present=any(row['payload']==2 for row in rows),
            notebook_enabled=any(row['payload']==2 and row['enabled'] for row in rows),
            disabled_this_read=changed,disabled_recent=list(self.audit))
