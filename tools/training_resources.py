"""Explicit one-worker memory policy with preserved PPO batch geometry."""
import copy
import json
from pathlib import Path


def disable_private_rendering(manifest):
    from tools.prepare_training_instance import read_ini
    from tools.train_session import validate_instance_config
    config=json.loads(Path(manifest['environment_config']).read_text())
    validate_instance_config(manifest,config)
    if not config.get('pose_only') or not config.get('parallel_worker'):
        raise ValueError('Null renderer requires a private pose-only worker')
    path=Path(manifest['application_data_path'])/'inis/PCSX2.ini'
    ini=read_ini(path);previous=ini['EmuCore/GS'].get('Renderer','-1')
    ini['EmuCore/GS']['Renderer']='11'
    with path.open('w',encoding='utf-8') as stream:ini.write(stream)
    return dict(renderer='Null',renderer_id=11,previous=previous,state_observations_only=True,
        source='https://github.com/PCSX2/pcsx2/blob/master/pcsx2/Config.h')


def disable_private_texture_preloading(manifest):
    from tools.prepare_training_instance import read_ini
    from tools.train_session import validate_instance_config
    config=json.loads(Path(manifest['environment_config']).read_text())
    validate_instance_config(manifest,config)
    if not config.get('pose_only') or not config.get('parallel_worker'):
        raise ValueError('Texture-preload test requires a private pose-only worker')
    path=Path(manifest['application_data_path'])/'inis/PCSX2.ini';ini=read_ini(path)
    previous=ini['EmuCore/GS'].get('texture_preloading','2');ini['EmuCore/GS']['texture_preloading']='0'
    with path.open('w',encoding='utf-8') as stream:ini.write(stream)
    return dict(texture_preloading=0,previous=previous,renderer_unchanged=True,state_observations_only=True)


def memory_profile(workers,low_memory=False):
    if workers not in (1,2,4):raise ValueError('Unsupported worker count')
    if low_memory and workers!=1:raise ValueError('Low-memory mode requires exactly one emulator')
    return dict(low_memory=low_memory,physical_reserve_gib=1.5 if low_memory else 4.,
        prelaunch_reserve_gib=2.75 if low_memory else 6.,commit_and_storage_guards_unchanged=True)


def collection_arguments(saved,workers,low_memory=False):
    memory_profile(workers,low_memory);result=copy.deepcopy(saved)
    if low_memory:result['num_steps']=saved['num_steps']*saved.get('num_envs',1)
    result['num_envs']=workers
    return result


def collection_migration(saved,current):
    old=dict(num_steps=saved['num_steps'],num_envs=saved.get('num_envs',1))
    new=dict(num_steps=current['num_steps'],num_envs=current['num_envs'])
    batch=old['num_steps']*old['num_envs']
    if new['num_envs']!=1 or batch!=new['num_steps'] or saved['num_minibatches']!=current['num_minibatches']:
        raise ValueError('Collection migration must preserve batch and minibatches with one worker')
    return dict(version='single_worker_same_batch_v1',previous=old,current=new,batch_size=batch,
        minibatch_size=batch//current['num_minibatches'],model_and_optimizer_restored=True)


def valid_collection_migration(record,saved,current):
    try:return record==collection_migration(saved,current)
    except (KeyError,TypeError,ValueError):return False
