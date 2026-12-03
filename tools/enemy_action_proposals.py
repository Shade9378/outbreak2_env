"""User-approved working pose guesses. No mapping below is visually verified."""

PROPOSED_POSES = {
    0x625910: {
        0: 'Lunge bite', 1: 'Quick bite',
        2: 'Target-bound bite / hold', 3: 'Bite recovery / disengage',
    },
    0x6EA6D0: {
        0: 'Claw swipe', 1: 'Claw swipe', 2: 'Pounce',
        3: 'Pounce follow-through', 4: 'Attack recovery',
        5: 'Repeated claw swipes', 6: 'Repeated claw swipes',
        7: 'Alternate pounce / strike', 8: 'Alternate pounce / strike',
    },
}
ELEPHANT_CANDIDATES = ['Trunk sweep', 'Stomp', 'Charge', 'Trunk grab/throw', 'Recovery']


def proposal_fields(handler, category, action):
    """Keep guesses separate from the confirmed pose field, which stays null."""
    if category != 2:return {}
    pose=PROPOSED_POSES.get(handler,{}).get(action)
    if pose:
        return dict(proposed_pose=pose,proposal_status='UNVERIFIED',
            proposal_basis='Working guess nominated for user verification; exact pose/ID mapping unverified.')
    if handler==0x61F210:
        return dict(candidate_poses=list(ELEPHANT_CANDIDATES),proposal_status='UNVERIFIED',
            proposal_basis='Unmapped candidate pool; no individual name assigned to this action ID.')
    return {}
