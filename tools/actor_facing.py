"""Actor root yaw: static-code verified angle encoding, visual alignment pending.

Actor +0x92 is i16 binary-angle yaw; one turn is 65536 units. The target
bearing helper uses atan2(delta X, delta Z), so horizontal direction is
(sin(yaw), cos(yaw)). This is body facing, not an eye/head or aim-pitch field.
"""
import math


def facing(raw, valid=True):
    if not valid or not isinstance(raw, int) or not -32768 <= raw <= 32767:
        return None
    unsigned = raw & 0xffff
    radians = unsigned * math.tau / 65536
    return dict(raw_i16=raw, raw_u16=unsigned, degrees=unsigned * 360 / 65536,
                direction_a=math.sin(radians), direction_b=math.cos(radians),
                confidence='PROBABLE body facing; static yaw encoding confirmed; visual alignment pending')


def label(value):
    if value is None:
        return 'Unknown'
    return f'{value["degrees"]:.1f}° [prob.]; raw {value["raw_i16"]}'
