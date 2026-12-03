"""Reproduce bounded completion-ratio metadata reads; never write game memory/files.

Run with the repository's Python interpreter. Original inputs are opened read-only.
Code evidence is retained separately in derived/completion_*_probe.json.
"""
import json
import struct
from pathlib import Path

from audit_zombie_actions import Module, ROOT


def game_completion_ratio(word0, word1, denominator):
    """Faithful 0x39A850 result, including its zero-denominator/u8 behavior.

    This does not validate snapshot freshness. A zero denominator returns 100
    in the game but must not be treated as evidence that a live run is complete.
    """
    if not all(isinstance(v, int) for v in (word0, word1, denominator)):
        raise ValueError('Integer inputs required')
    if not (0 <= word0 <= 0xffffffff and 0 <= word1 <= 0xffffffff
            and 0 <= denominator <= 255):
        raise ValueError('Inputs outside game field widths')
    count = word0.bit_count() + word1.bit_count()
    return 100 if denominator == 0 else ((100 * count) // denominator) & 255


def mine():
    module = Module(ROOT / 'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/0.dat')
    try:
        lookup = list(module.read(0x3a5300, 48))
        family_count = max(lookup) + 1
        pointers = struct.unpack('<' + 'I' * (family_count * 2),
                                 module.read(0x3a5330, family_count * 8))
        tables = []
        for index in range(family_count):
            groups, ids = [], set()
            for pointer in pointers[index*2:index*2+2]:
                records = []
                if pointer:
                    for record_index in range(64):
                        address = pointer + record_index * 10
                        raw = module.read(address, 10)
                        if raw[0] == 255:
                            break
                        values = struct.unpack('<5H', raw)
                        event_id = values[3]
                        if event_id >= 64:
                            raise ValueError('Event ID outside two-word bitfield')
                        ids.add(event_id)
                        records.append(dict(address=hex(address), u16=list(values),
                                            event_id=event_id, ranking_points=values[4]))
                    else:
                        raise ValueError('No terminator within bounded record limit')
                groups.append(dict(pointer=hex(pointer), records=records))
            tables.append(dict(table_index=index, groups=groups,
                               unique_event_ids=sorted(ids), denominator=len(ids)))
        return dict(scenario_lookup_address='0x3a5300', scenario_lookup_u8=lookup,
                    scenario_lookup_input='u16 at 0x0030095A',
                    pointer_table='0x3a5330', tables=tables,
                    bytes_read=module.bytes_read,
                    ratio_function='0x0039A850',
                    fields=dict(events_0='0x003D4EF8 u32', events_1='0x003D4EFC u32',
                                denominator='0x003D4F04 u8',
                                ranking_points='0x003D4F00 u32'),
                    formula='floor(100*(popcount(events_0)+popcount(events_1))/denominator) & 255; denominator=0 returns 100',
                    confidence='CONFIRMED static code; live update cadence/results comparison unverified')
    finally:
        module.stream.close()


if __name__ == '__main__':
    result = mine()
    output = ROOT / 'derived/completion_event_tables.json'
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(output=str(output), bytes_read=result['bytes_read'],
                          denominators=[r['denominator'] for r in result['tables']])))
