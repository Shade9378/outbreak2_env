"""Type-1 human-zombie labels; poses without visual evidence remain probable.

Dispatch addresses/evidence are reproduced in derived/zombie_dispatch_audit.json.
Storage bounds include padding; they do not establish valid runtime IDs.
"""
ACTION_LABELS = {
    (1,0): 'Idle / waiting', (1,1): 'Route wandering', (1,23): 'Route wandering',
    (1,4): 'Pursuing target', (1,31): 'Pursuing · attack cooldown',
    (1,26): 'Prone wandering', (1,27): 'Prone pursuit',
    (1,34): 'Lying · proximity wake', (1,35): 'Lying · proximity wake',
    (1,37): 'Position correction', (2,6): 'Attempting grab',
    (2,5): 'Attempting grab (prone)', (2,0): 'Grab / bite sequence',
    (2,1): 'Grab / bite sequence', (2,2): 'Grab / bite sequence (prone)',
    (2,8): 'Grab / bite sequence · variant unresolved', (3,5): 'Grab interrupted · knocked down',
    (4,1): 'Getting up', (4,3): 'Getting up', (4,12): 'Getting up',
    (5,34): 'Waiting for scripted activation', (5,35): 'Waiting for scripted activation',
    (7,0): 'Door approach / transition', (7,3): 'Door approach / transition',

    (1,21): 'Idle / waiting', (1,22): 'Idle / waiting',

    (2,3): 'Attacking · variant 3 (pose unverified)',
    (2,9): 'Attacking · variant 9 (pose unverified)',
    (2,11): 'Untargeted attack · pose unverified',
    (2,12): 'Attacking · variant 12 (pose unverified)',
    (2,7): 'Special grab attempt · probable',
    (2,10): 'Attack-associated fall / recovery · probable',
    (3,2): 'Damage-down reaction · probable', (3,3): 'Damage-down reaction · probable',
    (4,0): 'Lying / prone · probable', (4,2): 'Lying / prone · probable',
    (4,4): 'Recovering · pose unverified', (4,6): 'Getting up · alternate pose probable',
    (5,4): 'Scripted prone wait · probable', (5,5): 'Scripted prone wait · probable',
    (5,7): 'Scripted pose wait · pose unverified',
    (5,38): 'Scripted prone hold · probable', (5,39): 'Scripted prone hold · probable',
    (5,40): 'Scripted fall / get-up sequence · probable',
    (5,31): 'Behavior redispatch · pose unresolved',
}
for _action in range(42,50):
    ACTION_LABELS[5,_action] = ACTION_LABELS[5,31]

NO_OP = {(1,a) for a in (2,3,7,8,15,16)} | {(2,4),(5,15),(5,16)}
EMPTY = {(1,a) for a in (38,39)} | {(2,a) for a in (13,14,15)} | {
    (3,10),(3,11),(4,13),(4,14),(4,15),(5,50),(5,51),(7,6),(7,7),(10,5)}
SHARED_PLAYBACK = (6,8,9,11)


def structural_label(category, action):
    if (category,action) in NO_OP: return 'No-op dispatch entry'
    if (category,action) in EMPTY: return 'Empty dispatch entry · invalid/padding'
    if category in SHARED_PLAYBACK: return 'Shared animation playback · pose unresolved'
    if category == 0: return 'Creature initialization · spawn behavior unresolved'
    if category == 10 and action in range(5): return 'Alternate behavior family · pose unresolved'
    if category == 5 and action in range(50): return 'Scripted behavior · exact action unresolved'
    return None
