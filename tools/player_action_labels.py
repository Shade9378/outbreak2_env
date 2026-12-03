"""Human action hypotheses; table structure does not establish visible poses."""
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1]/'derived/player_action_dispatch.json'
try:
    ENTRIES = {(e['category'], e['action']): e for e in
               json.loads(CATALOG.read_text(encoding='utf-8'))['entries']}
except (OSError, ValueError, KeyError):
    ENTRIES = {}


def interpretation(category, action, handler):
    """Return confidence separately; no animation-bank or phase guesses."""
    if handler == '0x691f60':
        return 'Idle / neutral sequence', 'PROBABLE'
    if category == 1:
        if action in (1, 2):
            return ('Turn right; negative heading; tentative user observation' if action == 1 else
                    'Turn left; positive heading; tentative user observation'), 'PROBABLE'
        if action in range(3, 6):
            return 'Walking' + ('; heading decreases' if action == 4 else
                                '; heading increases' if action == 5 else ''), 'PROBABLE'
        if action in range(6, 9):
            return 'Running' + ('; heading decreases' if action == 7 else
                                '; heading increases' if action == 8 else ''), 'USER-OBSERVED Alyssa; other humans unverified'
        if action in range(9, 12):
            return 'Backward movement' + ('; heading decreases' if action == 10 else
                                          '; heading increases' if action == 11 else ''), 'USER-OBSERVED Alyssa; other humans unverified'
    if category == 2 and action == 1:
        return 'Weapon ready', 'USER-OBSERVED; character/weapon context unverified'
    if category == 2 and action == 2:
        return 'Weapon-use sequence (fire / reload unresolved)', 'UNKNOWN exact action'
    if category == 5 and handler == '0x668790':
        return 'Reaction reset to neutral', 'CONFIRMED operation; pose unverified'
    if category == 5 and action == 1:
        return 'Grabbed', 'USER-OBSERVED; character/enemy context unverified'
    return None, 'UNKNOWN'


def player_action(sample):
    fields = ('action_category', 'action_id', 'action_phase', 'player_allocated')
    if any(sample.get(n) is None or sample.get(n+'_start') is None for n in fields):
        return 'Not decoded: coherent live action sample unavailable'
    if any(sample[n] != sample[n+'_start'] for n in fields):
        return 'Changing / unavailable'
    if not sample['player_allocated']:
        return 'Inactive player slot'
    category, action, phase = (sample[n] for n in fields[:3])
    raw = f'{category}/{action} phase {phase}'
    if (category,action,phase)==(2,5,51):
        return f'PROBABLE: Turn right while weapon ready · {raw} (tentative user observation; character/weapon context unverified)'
    if (category,action,phase)==(2,6,61):
        return f'USER-OBSERVED; character/weapon context unverified: Turn left while weapon ready · {raw}'
    if (category,action,phase)==(2,9,2):
        return f'PROBABLE: Weapon-ready turn/stop transition · {raw} (tentative user observation; direction unresolved)'
    if (category,action,phase)==(2,3,25):
        return f'USER-OBSERVED; character context unverified: Push against object · {raw} (object identity and movement/success unverified)'
    if category==2 and action==18 and phase in (21,23):
        return f'USER-OBSERVED; character context unverified: Stun gun attack animation · {raw} (hit/effect timing unverified)'
    if (category,action,phase)==(2,3,21):
        return f'PROBABLE: Melee attack animation · {raw} (tentative user observation; weapon/character context and hit timing unverified)'
    if (category,action,phase)==(1,47,1):
        return f'USER-OBSERVED; character/weapon context unverified: Weapon change · {raw}'
    if (category,action,phase)==(3,1,1):
        return f'USER-OBSERVED; character/attacker context unverified: Attacked · {raw}'
    if category==2 and action==0 and phase in (11,12,13):
        return f'USER-OBSERVED; character/weapon context unverified: Weapon-ready transition · {raw} (into weapon ready)'
    if (category,action,phase)==(2,7,21):
        return f'USER-OBSERVED; character/weapon context unverified: Weapon-ready transition · {raw} (direction unresolved)'
    if category==2 and action in (0,7):
        return f'PROBABLE: Weapon-ready transition · {raw} (unverified family generalization; phase meaning and direction unresolved)'
    entry = ENTRIES.get((category, action))
    if entry:
        label, confidence = interpretation(category, action, entry['handler'])
        if label:
            return f'{confidence}: {label} · {raw} (phase meaning unresolved)'
        group = {1:'Normal', 2:'Weapon-associated', 5:'Reaction'}[category]
        return f'Not decoded: {group} pose · {raw}'
    if category in (7, 8, 9, 10, 11, 12, 13):
        return f'No-op execution category; pose unresolved · {raw}'
    return f'Not decoded: unchecked category/action · {raw}'
