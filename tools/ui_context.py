"""Guarded live UI context for the tested US inventory/map manager."""

UI_FIELDS = ('ui_kind', 'ui_active')
NAMES = {0: 'gameplay', 1: 'inventory', 2: 'map', 4: 'pause'}


def ui_context(sample):
    if any(not isinstance(sample.get(k), int) or sample[k] != sample.get(k+'_start') for k in UI_FIELDS):
        return dict(kind=None, name='unknown', valid=False, active=None)
    kind, active = (sample[k] for k in UI_FIELDS)
    action_keys=('action_category','action_id','action_phase')
    pickup=(kind==1 and active==0 and sample.get('player_allocated')==sample.get('player_allocated_start')==1 and
            all(sample.get(k)==sample.get(k+'_start') for k in action_keys) and
            tuple(sample.get(k) for k in action_keys)==(1,22,5))
    if pickup:return dict(kind=3,name='pickup_prompt',valid=True,active=True,submenu=False)
    if not 0 <= kind <= 255 or active not in (0, 1) or bool(kind) != bool(active):
        return dict(kind=kind, name='changing', valid=False, active=None)
    submenu=False if kind!=1 else None
    if kind==1 and sample.get('ui_submenu') in (0,1) and sample['ui_submenu']==sample.get('ui_submenu_start'):
        submenu=bool(sample['ui_submenu'])
    return dict(kind=kind, name=NAMES.get(kind, 'other_ui'), valid=True, active=bool(active),submenu=submenu,
        submenu_raw=sample.get('ui_submenu'),submenu_start_raw=sample.get('ui_submenu_start'),
        submenu_reason=('not_inventory' if kind!=1 else 'known' if submenu is not None else
                        'changing' if sample.get('ui_submenu')!=sample.get('ui_submenu_start') else 'unsupported_or_missing'))
