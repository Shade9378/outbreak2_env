"""Narrow compatibility for inventory observation refresh on existing policies."""
import copy

INVENTORY_REFRESH_FIELDS={'inventory_context_refresh_updates':4,'inventory_context_refresh_attempts':6,
                          'inventory_unknown_submenu_withholds_input':True}


def inventory_refresh_compatible(previous,current):
    if previous==current:return True
    old=copy.deepcopy(previous);new=copy.deepcopy(current)
    old_catalog=old.get('action_catalog');new_catalog=new.get('action_catalog')
    if not isinstance(old_catalog,dict) or not isinstance(new_catalog,dict):return False
    for key,value in INVENTORY_REFRESH_FIELDS.items():
        if new_catalog.get('execution',{}).get(key)!=value:return False
        if key in old_catalog.get('execution',{}) and old_catalog['execution'][key]!=value:return False
        old_catalog.get('execution',{}).pop(key,None);new_catalog.get('execution',{}).pop(key,None)
    old_catalog.pop('sha256',None);new_catalog.pop('sha256',None)
    return old==new


BEARING_EQUIVALENT_HASHES={
    'cdfd2e07d46e38c90d33b312ff60b82835e64b705f2cd52587010b9cd627302c',
    '7ef648e5d19ec1d3fb93776bfee73bca11893f6f00c47c46efac07fa3b74dc74',
}


def normalized_bearing_fingerprint(previous,current):
    normalized=copy.deepcopy(previous)
    before=normalized.get('notebook_bearing',{});after=current.get('notebook_bearing',{})
    if before.get('version')!='target_bearing_v1' or after.get('version')!='target_bearing_v1':return normalized
    if before.get('source_sha256') not in BEARING_EQUIVALENT_HASHES or after.get('source_sha256') not in BEARING_EQUIVALENT_HASHES:return normalized
    if {k:v for k,v in before.items() if k!='source_sha256'}!={k:v for k,v in after.items() if k!='source_sha256'}:return normalized
    before['source_sha256']=after['source_sha256']
    return normalized


def bearing_refresh_compatible(previous,current):
    return normalized_bearing_fingerprint(previous,current)==current
