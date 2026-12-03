"""Code-traced door traversal candidate; live timing/coverage not yet verified."""



TRAVERSAL_ACTIONS = {1:(23,95), 2:(23,95), 7:(42,44), 26:(103,104),
                     31:(42,104), 41:(103,104)}


def zoo_gate_loading_candidate(diagnostics,state):
    raw=diagnostics.get('door_interaction',{})
    motion=diagnostics.get('player_action',[])
    return bool(state.get('valid') is True and state.get('gate_solved') is True and
        diagnostics.get('room') in (3,4) and diagnostics.get('player_action_valid') is True and
        len(motion)==3 and motion[0]==1 and motion[1] in (1,2,3,4,5,6) and motion[2]==2 and raw.get('coherent') is True and
        raw.get('variant')==2 and raw.get('mode')==1)


def door_transition(sample):
    unknown=dict(active=None, control_unavailable=None, confidence='UNKNOWN')
    action_fields=('player_allocated','action_category','action_id','action_phase')
    if any(sample.get(n) is None or sample[n]!=sample.get(n+'_start') for n in action_fields):
        return dict(unknown,label='Unknown (changing / unavailable)')
    if not sample['player_allocated']:
        return dict(unknown,label='Unknown (player inactive)')
    fields=('door_interaction_variant','door_traversal_mode')
    if any(sample.get(n) is None or sample[n]!=sample.get(n+'_start') for n in fields):
        return dict(unknown,label='Unknown (interaction changing / unavailable)')
    variant,mode=(sample[n] for n in fields)
    category,action=sample['action_category'],sample['action_id']
    if category==1 and action in TRAVERSAL_ACTIONS.get(variant,()):
        if mode==1:
            return dict(active=True,control_unavailable=True,confidence='PROBABLE',
                        label='Yes [prob.]; control unavailable [prob.]')
        if mode==0:
            return dict(active=False,control_unavailable=None,confidence='PROBABLE',
                        label='No room traversal; door interaction [prob.]')
        return dict(unknown,label=f'Unknown (traversal mode {mode})')

    if category==1 and action in (23,42,44,95,103,104):
        return dict(unknown,label=f'Unknown (interaction variant {variant})')
    return dict(active=False,control_unavailable=None,confidence='PROBABLE',
                label='No')
