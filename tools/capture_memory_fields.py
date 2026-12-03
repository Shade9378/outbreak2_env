"""Bounded read-only PINE capture of arbitrary named typed fields."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from log_r020_transition import ReadOnlyPine

TYPES = {'u8': (0, 'B'), 'i8': (0, 'b'), 'u16': (1, 'H'), 'i16': (1, 'h'), 'u32': (2, 'I'), 'i32': (2, 'i'), 'f32': (2, 'f')}


def field(text):
    try:
        name, address, data_type = text.split(':')
        opcode, fmt = TYPES[data_type]
        address = int(address, 0)
        if not name or not 0 <= address <= 0x02000000 - {'B': 1, 'b': 1, 'H': 2, 'h': 2, 'I': 4, 'i': 4, 'f': 4}[fmt]:
            raise ValueError('Invalid name or address')
        return name, opcode, address, fmt
    except (ValueError, KeyError) as exc:
        raise argparse.ArgumentTypeError('Expected NAME:ADDRESS:TYPE within EE RAM') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fields', nargs='+', type=field)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--hz', type=float, default=10)
    parser.add_argument('--port', type=int, default=28011)
    parser.add_argument('--label', default='unlabeled')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 300 or not 1 <= args.hz <= 20:
        parser.error('Use 1–300 seconds and 1–20 Hz')
    if len({f[0] for f in args.fields}) != len(args.fields):
        parser.error('Field names must be unique')
    pine = ReadOnlyPine(args.port)
    try:
        game = pine.string(12)
        if game.replace('_', '-').replace('.', '') != 'SLUS-20984':
            raise RuntimeError(f'Unexpected game: {game}')
        folder = Path(__file__).resolve().parents[1] / 'derived/runtime'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ('memory_fields_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '.jsonl')
        rows = []
        with path.open('x', encoding='utf-8') as output:
            metadata = dict(kind='metadata', game_id=game, label=args.label, hz=args.hz, fields=[dict(name=n, address=hex(a), format=f) for n, _, a, f in args.fields], atomicity='sequential reads within each batch')
            output.write(json.dumps(metadata) + '\n')
            print('Recording:', path, flush=True)
            start = time.monotonic()
            try:
                while time.monotonic() - start < args.seconds:
                    row = pine.snapshot(args.fields)
                    row.update(kind='sample', elapsed_seconds=time.monotonic()-start)
                    output.write(json.dumps(row, allow_nan=False) + '\n')
                    output.flush()
                    rows.append(row)
                    time.sleep(max(0, start + len(rows)/args.hz - time.monotonic()))
            except KeyboardInterrupt:
                print('Stopped by user', flush=True)
        summary = dict(samples=len(rows), label=args.label, fields={})
        for key in ['emulator_status_raw'] + [f[0] for f in args.fields]:
            values = [row[key] for row in rows]
            valid = [v for v in values if v is not None]
            summary['fields'][key] = dict(min=min(valid) if valid else None, max=max(valid) if valid else None, first=values[0] if values else None, last=values[-1] if values else None, changes=sum(a != b for a,b in zip(values, values[1:])))
        path.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        pine.sock.close()


if __name__ == '__main__':
    main()
