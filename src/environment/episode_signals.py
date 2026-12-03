PROFILE = 'us_single_player_results_v1'
RESULTS_POINTER = 0x898B80
PROGRAM_POINTER = 0x3009B4


def documented_profile():
    return dict(name=PROFILE,failure_verified=True,success_verified=True,results_verified=True,
                verification_basis=dict(
                    failure='two natural viral deaths and a live environment failure/results/reset',
                    success='static clear-script setter0x6C016C and independent score/rank/survivor-count consumers; no positive live full clear observed',
                    results='two live result-state1 failure screens and static setup ordering'))


def profile_verified(config, signal):
    profile=config.get('episode_profile') or {}
    return profile.get('name')==PROFILE and profile.get(signal+'_verified') is True


def fields(field):
    layout=(('failure',0x4DB437,'u8'),('clear_flag',0x3D4EF6,'u8'),
            ('result_mode',0x4DB3B9,'u8'),('stage',0x30097B,'u8'),
            ('results_pointer',RESULTS_POINTER,'u32'),('program_pointer',PROGRAM_POINTER,'u32'))
    return [field('episode_'+name+suffix,address,kind)
            for suffix in ('_start','') for name,address,kind in layout]


def result_pointer(values):
    pointer=values.get('episode_results_pointer')
    if not isinstance(pointer,int) or not 0x100000<=pointer<=0x1fffa00 or pointer%4:return None
    for name in ('results_pointer','program_pointer','result_mode','stage'):
        if values.get('episode_'+name)!=values.get('episode_'+name+'_start'):return None
    if values.get('episode_program_pointer')!=pointer:return None
    if values.get('episode_result_mode')!=1 or values.get('episode_stage')!=0:return None
    return pointer


def interpret(values):
    stable=all(values.get('episode_'+k) is not None and values.get('episode_'+k)==values.get('episode_'+k+'_start')
               for k in ('failure','clear_flag'))
    if 'episode_failure_guard' in values:
        stable=stable and values.get('episode_failure_guard')==values.get('episode_failure') and values.get('episode_clear_flag_guard')==values.get('episode_clear_flag')
    failure=stable and values['episode_failure']==1
    pointer=result_pointer(values)
    state=values.get('episode_result_state')
    ready=(pointer is not None and values.get('episode_failure') in (0,1) and
           values.get('episode_clear_flag') in (0,1) and
           isinstance(state,int) and state in (1,2,3) and
           state==values.get('episode_result_state_guard') and
           values.get('episode_results_pointer_guard')==pointer==values.get('episode_program_pointer_guard') and
           values.get('episode_failure_guard')==values.get('episode_failure') and
           values.get('episode_clear_flag_guard')==values.get('episode_clear_flag') and
           values.get('episode_result_mode_guard')==1 and values.get('episode_stage_guard')==0 and stable)
    clear_flag=values.get('episode_clear_flag')
    success=bool(stable and clear_flag==1)
    return dict(failure=bool(failure),success=success,results_ready=bool(ready),
                clear_flag=clear_flag,result_state=state,profile=PROFILE)
