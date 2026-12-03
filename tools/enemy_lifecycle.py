"""Shared observation policy for the decoded human-zombie removal lifecycle."""


def body_removal_state(kind, category, action):
    """Exclude removal/respawn paths, not damage, seated idle or getting up.

    These actions are not proof of permanent death. Re-evaluate each snapshot
    so a respawned/reused slot can become observable again.
    """
    return kind == 1 and category == 4 and action in (7, 8, 9, 10, 11)
