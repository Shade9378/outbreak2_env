"""Family-specific structural labels; unknown poses remain explicit."""
from functools import lru_cache
import json
from pathlib import Path
from enemy_action_proposals import proposal_fields


@lru_cache(maxsize=1)
def catalog():
    try:
        data=json.loads((Path(__file__).resolve().parents[1]/'derived/enemy_actions.json').read_text())
    except (OSError,ValueError):return {},{}
    return ({r['type']:r for r in data['types']},
            {int(f['handler'],16):f for f in data['checked_families']})


def family_action(kind,category,action,phase,handler=None,handler_stable=True):
    types,families=catalog();mapping=types.get(kind)
    if mapping is None:return 'Not decoded for this creature'
    if handler is None:return 'Not decoded · behavior callback unavailable'
    if not handler_stable:return 'Changing / unavailable behavior callback'
    expected=int(mapping['handler'],16)
    if handler!=expected:return 'Not decoded · alternate behavior callback'
    family=families.get(handler)
    if family is None:return 'Not decoded · handler identified; action unresolved'
    entry=next((r for r in family['entries'] if (r['category'],r['action'])==(category,action)),None)
    if entry is None:return 'Not decoded · outside checked action table'
    proposal=proposal_fields(handler,category,action)
    if proposal.get('proposed_pose'):
        label='UNVERIFIED · '+proposal['proposed_pose']
        if handler==0x625910 and (category,action,phase)==(2,2,1):
            label+=' · code supports target-bound movement'
        return label
    if proposal.get('candidate_poses'):
        return 'UNVERIFIED · move unmapped; candidates: '+ ' / '.join(proposal['candidate_poses'])
    if entry['semantic_confidence']=='UNKNOWN':
        return entry['interpretation']+' · exact meaning unresolved'
    return entry['interpretation']+' · probable; pose unresolved'
