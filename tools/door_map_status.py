"""Conservative display of repository-documented door-state candidates.

No runtime-slot-to-map-door association is inferred. Bindings are manual.
"""
COLORS={'locked':'#c62828','unlocked':'#208442','open':'#147bd1',
        'changing':'#b58300','unknown':'#7b8490'}
PROFILES={
    1:dict(lock_field='door1_lock_raw',locked=3,unlocked=2,state_field='door1_state_raw'),
    2:dict(lock_field='door2_lock_raw',locked=12,unlocked=4,state_field=None),
    3:dict(lock_field='door3_lock_raw_unverified',locked=2,unlocked=0,state_field=None),
}


def door_key(room_id,index,connections):
    endpoint=f'{room_id}:T{index}'
    for link in connections:
        if link['kind_raw']!=0:continue
        a=f'{link["source_room"]}:T{link["source_transition_index"]}'
        b=f'{link["target_room"]}:T{link["target_transition_index"]}'
        if endpoint in (a,b) and link['reciprocal_candidate']:
            return ' ↔ '.join(sorted((a,b)))
    return endpoint


def door_status(sample,slot):
    if sample is None or type(slot) is not int or slot not in PROFILES:return 'unknown'
    profile=PROFILES[slot]
    if profile['state_field']:
        state=sample.get(profile['state_field'])
        if state==2:return 'open'
        if state==1:return 'changing'

        if state!=0:return 'unknown'
    raw=sample.get(profile['lock_field'])
    if raw==profile['locked']:return 'locked'
    if raw==profile['unlocked']:return 'unlocked'
    return 'unknown'
