"""Read a bounded EE RAM block and rank actor-layout candidates offline."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct

from log_r020_transition import ReadOnlyPine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=lambda s: int(s, 0), required=True)
    parser.add_argument('--size', type=lambda s: int(s, 0), required=True)
    parser.add_argument('--port', type=int, default=28011)
    args = parser.parse_args()
    if args.start % 4 or args.size % 4 or not 4 <= args.size <= 65536 or not 0 <= args.start <= 0x02000000-args.size:
        parser.error('Use aligned start/size, 4–65536 bytes, within EE RAM')
    pine = ReadOnlyPine(args.port)
    try:
        game = pine.string(12)
        if game.replace('_', '-').replace('.', '') != 'SLUS-20984':
            raise RuntimeError(f'Unexpected game {game}')
        player = pine.snapshot([('a', 2, 0x004C5E48, 'f'), ('b', 2, 0x004C5E50, 'f')])
        data = bytearray()
        for start in range(args.start, args.start+args.size, 1024):
            end = min(start+1024, args.start+args.size)
            data.extend(pine.request([(2, address) for address in range(start, end, 4)]))
        candidates = []
        coordinate_pairs = []
        for offset in range(0, len(data)-12, 4):
            a = struct.unpack_from('<f', data, offset)[0]
            b = struct.unpack_from('<f', data, offset+8)[0]
            if not all(math.isfinite(v) and 1000 < abs(v) < 50000 for v in (a,b)):
                continue
            distance = math.hypot(a-player['a'], b-player['b']) if player['a'] is not None and player['b'] is not None else None
            if distance is not None and distance > 5000:
                continue
            address = args.start+offset
            coordinate_pairs.append(dict(a_address=hex(address), b_address=hex(address+8), a=a, b=b, distance=distance))
            base = offset-0x78
            if base < 0 or base+0x58C > len(data):
                continue
            health = struct.unpack_from('<h', data, base+0x580)[0]
            actor_id = struct.unpack_from('<H', data, base+0x222)[0]
            actor_type = data[base+0x43]
            type_copy = data[base+0x58A]
            if 0 < health <= 10000 and 0 < actor_id < 4096:
                candidates.append(dict(base=hex(args.start+base), a_address=hex(address), b_address=hex(address+8), health_address=hex(args.start+base+0x580), id_address=hex(args.start+base+0x222), type_address=hex(args.start+base+0x43), a=a, b=b, health=health, actor_id=actor_id, type=actor_type, type_copy=type_copy, types_agree=actor_type==type_copy, distance=distance))
        folder = Path(__file__).resolve().parents[1]/'derived/runtime'
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder/('actor_localization_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
        stem.with_suffix('.bin').write_bytes(data)
        report = dict(start=hex(args.start), size=args.size, player=player, candidates=candidates, nearby_coordinate_pairs=coordinate_pairs, limitations='Sequential bounded reads; layout hypotheses may match unrelated objects. Requires distinct positions or movement correlation to identify visible enemies.')
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print('Saved',stem.with_suffix('.json'))
        print(json.dumps(dict(player=player,candidates=candidates,nearby_coordinate_pair_count=len(coordinate_pairs)), indent=2))
    finally:
        pine.sock.close()


if __name__ == '__main__':
    main()
