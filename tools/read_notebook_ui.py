"""Read a code-referenced file-viewer structure on the owned diagnostic port."""
import json
from pathlib import Path
from src.environment.pcsx2_backend import PineClient,Field


def main():
    client=PineClient(28111,timeout=2)
    try:
        if client.game_id()!='SLUS-20984':raise RuntimeError('Game mismatch')
        header=client.read([Field('pointer',0x7B6548,'u32'),Field('file_mode',0x7BAA7E,'u8')])
        pointer=header['pointer']
        if not 0x10000<=pointer<0x2000000-0x3AC0:raise RuntimeError('Invalid file-manager pointer')
        values=client.read([Field(f'{offset:04x}',pointer+offset,'u8') for offset in range(0x3A90,0x3AB0)])
        print(json.dumps(dict(header=header,values=values)),flush=True)
    finally:client.close()


if __name__=='__main__':main()
