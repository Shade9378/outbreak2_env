"""Read only the eight denominator entries identified by cached virus code."""
import json
import struct
from audit_zombie_actions import Module, ROOT

CHARACTERS = ('Kevin', 'Mark', 'Jim', 'George', 'David', 'Alyssa', 'Yoko', 'Cindy')


def mine():
    module = Module(ROOT / 'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    try:
        raw = module.read(0x776C00, 32)
        values = struct.unpack('<8I', raw)
        if not all(values) or values[5] != 201600:
            raise ValueError('Table does not agree with existing Alyssa calibration')
        return dict(table_address='0x00776C00', raw_hex=raw.hex(' '),
            bytes_read=module.bytes_read,
            formula='100 * u32(actor+0xBC4) / u32(table + 4*u8(actor+0xBB0))',
            evidence='Cached player_constructor_candidates.json, 0x0068D310–0x0068D39C',
            confidence='CONFIRMED static formula/table; live non-Alyssa display correlation pending',
            characters=[dict(id=i, name=name, denominator=value,
                             address=f'0x{0x776C00+4*i:08X}')
                        for i, (name, value) in enumerate(zip(CHARACTERS, values))],
            limitations=['Eight base-character IDs only; other indices uninspected.',
                         'Denominator does not by itself determine infection growth rate.',
                         'Modified live tables are not captured by this static read.'])
    finally:
        module.stream.close()


if __name__ == '__main__':
    result = mine()
    target = ROOT / 'derived/player_virus_denominators.json'
    target.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
