"""Targeted read-only capture of elephant window-action transform 33.

Static code links action 5/3 to definition 0x35, shape type 3 and transform
index 33. Its anatomical identity and live attack activation are UNVERIFIED.
No scanning, game inputs, memory writes, or automatic map relocation.
"""
import math

ACTOR_START, STRIDE, COUNT = 0x44DE90, 0xDB0, 50
CALLBACK, NODE_INDEX = 0x61F210, 33


def pointer(value, size):
    return isinstance(value, int) and 0x100000 <= value <= 0x2000000-size and value % 4 == 0


def candidate_endpoints(matrix):
    """Mirror 0x1DA690's three basis vectors plus separate translation.

Definition 0x772160: local start (0,0,100), direction (0,0,-1),
extent 200. Anatomical interpretation remains unverified.
"""
    if len(matrix) != 16 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in matrix):
        return None
    start = [matrix[12+i] + 100*matrix[8+i] for i in range(3)]
    end = [start[i] - 200*matrix[8+i] for i in range(3)]
    if not all(abs(v) < 1000000 for v in start+end):
        return None
    return dict(start_xyz=start, end_xyz=end,
                confidence='PROBABLE calculation; live location and anatomical identity UNVERIFIED')


def display_segment(sample, actor):
    """Return guarded diagnostic geometry, never a replacement actor position."""
    slot=(actor-ACTOR_START)//STRIDE
    if actor != ACTOR_START+slot*STRIDE or not 0<=slot<COUNT:
        return None
    prefix=f'enemy_{slot}_'
    for key,value in dict(allocated=1,type=32,behavior_handler=CALLBACK,
                          action_category=5,action_id=3).items():
        if sample.get(prefix+key)!=value or sample.get(prefix+key+'_start')!=value:
            return None
    for probe in sample.get('_elephant_window_probe',[]):
        if (probe.get('actor')!=hex(actor) or probe.get('node_index')!=NODE_INDEX
                or probe.get('guards_stable') is not True):
            continue
        matrix=probe.get('matrix_f32',[])
        segment=candidate_endpoints(matrix)
        if segment is None:
            return None

        if any(abs(sum(matrix[4*i+j]**2 for j in range(3))-1)>0.05 for i in range(3)):
            return None
        return segment
    return None


def capture(pine, sample):
    """At most two matching actors; follow only their exact node-33 pointers.

Reads are sequential, not atomic. Identity/phase/pointer/frame guards flag
changes; an unchanged frame still does not prove a visually matched hitbox.
"""
    results = []
    for slot in range(COUNT):
        if len(results) >= 2:
            break
        p = f'enemy_{slot}_'
        expected = {'allocated': 1, 'type': 32, 'behavior_handler': CALLBACK,
                    'action_category': 5, 'action_id': 3}
        if not all(sample.get(p+k) == v and sample.get(p+k+'_start') == v for k,v in expected.items()):
            continue
        if sample.get(p+'action_phase') != sample.get(p+'action_phase_start'):
            continue
        actor = ACTOR_START+slot*STRIDE
        result = dict(slot=slot, actor=hex(actor), node_index=NODE_INDEX,
                      meaning='Window-action collision transform candidate; not verified head/trunk',
                      definition='0x770150', shape_definition='0x772160')
        results.append(result)
        try:
            first = pine.snapshot([('model',2,actor+0x34,'I'), ('frame',2,0x830D08,'f')])
            model = first['model']
            if not pointer(model, 0x820+4*(NODE_INDEX+1)):
                result['status'] = 'invalid model pointer'; continue
            node_slot = model+0x820+4*NODE_INDEX
            second = pine.snapshot([('matrix_pointer',2,node_slot,'I')])
            address = second['matrix_pointer']
            if not pointer(address,64):
                result['status'] = 'invalid transform pointer'; continue
            fields = [(f'm{i}',2,address+4*i,'f') for i in range(16)]
            fields += [('model_end',2,actor+0x34,'I'),('matrix_pointer_end',2,node_slot,'I'),
                       ('allocated',0,actor,'B'),('type',0,actor+3,'B'),
                       ('behavior_handler',2,actor+0x14,'I'),
                       ('action_category',0,actor+8,'B'),('action_id',0,actor+9,'B'),
                       ('phase',0,actor+10,'B'),('actor_gate',0,actor+0x115,'B'),
                       ('frame_end',2,0x830D08,'f')]
            last = pine.snapshot(fields)
            matrix = [last[f'm{i}'] for i in range(16)]
            stable = (all(last[k] == v for k,v in expected.items())
                      and last['phase'] == sample[p+'action_phase']
                      and model == last['model_end'] and address == last['matrix_pointer_end']
                      and isinstance(first['frame'], (int,float)) and math.isfinite(first['frame'])
                      and first['frame'] == last['frame_end'])
            result.update(model_pointer=hex(model), matrix_pointer=hex(address), matrix_f32=matrix,
                          guards_stable=stable, actor_gate_115=last['actor_gate'],
                          frame_start=first['frame'], frame_end=last['frame_end'],
                          status='captured; UNVERIFIED' if stable else 'changed during read; unusable')
            result['candidate_segment'] = candidate_endpoints(matrix) if stable else None
            result['attack_active'] = None
        except (OSError, ValueError, RuntimeError) as exc:
            result.update(status='capture failed', error=str(exc))
        if len(results) >= 2:
            break
    return results
