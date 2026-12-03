"""Recover and verify completed exit training after the final metadata error."""
import csv
import hashlib
import json
import socket
from collections import Counter
from pathlib import Path
import psutil
import torch
from tools.cleanrl_runtime import reward_signature


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root=Path(__file__).resolve().parents[1];base=root/'derived/verification/parallel_ppo_restaurant_exit_train_20261130';folder=base/'training'
    training=json.loads((folder/'summary.json').read_text());progress=json.loads((folder/'curriculum_progress.json').read_text())
    configuration=json.loads((folder/'run_config.json').read_text())
    source_path=root/'derived/verification/parallel_ppo_curriculum100_20261130/training/last.pt'
    source=torch.load(source_path,map_location='cpu',weights_only=True);seed=torch.load(base/'stage_seed.pt',map_location='cpu',weights_only=True)
    last=torch.load(folder/'last.pt',map_location='cpu',weights_only=True);best=torch.load(folder/'best_training_window.pt',map_location='cpu',weights_only=True)
    assert digest(source_path)=='f6d538ec9ad3b3a19f3dc889c4a47212ea0bc7ab26f005f4f8d360e0c2f3326f'
    assert all(torch.equal(seed['agent'][key][:5],value) if key in ('actor.4.weight','actor.4.bias') else torch.equal(seed['agent'][key],value) for key,value in source['agent'].items())
    assert seed['optimizer']['state']=={} and seed['interface']==last['interface'] and last['interface']['action_count']==7
    assert reward_signature(seed['configuration'])==reward_signature(last['configuration'])
    assert last['global_step']==seed['global_step']+training['steps_this_run'] and last['updates']==seed['updates']+training['updates_this_run']
    assert all(torch.isfinite(value).all() for value in last['agent'].values())
    assert any(not torch.equal(seed['agent'][key],last['agent'][key]) for key in seed['agent'])
    assert training['error'] is None and training['resource_stop_reason'] is None and training['checkpoint_error'] is None
    assert progress['completed_episodes']==32 and progress['successes']==0 and progress['stop_reason']=='pickup_success_plateau'
    episodes=training['episodes'];counts=Counter(name for episode in episodes for name in episode.get('task_milestones',[]))
    for name in ('restaurant_entry','notebook_acquired','notebook_read_exit','returned_outside'):counts.setdefault(name,0)
    assert counts['restaurant_entry']==27 and counts['notebook_acquired']==20 and counts['notebook_read_exit']==19 and counts['returned_outside']==0
    assert all(not episode['task_success'] and episode['player_health']==2000 for episode in episodes)
    processes=[]
    for index in range(4):
        config=json.loads((base/f'worker_{index}/environment.local.json').read_text());owned=config['owned_process']
        try:process=psutil.Process(owned['pid']);alive=process.create_time()==owned['created']
        except psutil.NoSuchProcess:alive=False
        assert not alive;processes.append(dict(pid=owned['pid'],owned_identity_stopped=True))
        with socket.socket() as probe:
            probe.settimeout(.2);assert probe.connect_ex(('127.0.0.1',config['port']))!=0
    manifest=json.loads((root/'derived/training/emulator/instance.json').read_text())
    checks=dict(source_checkpoint=True,original_save=digest(manifest['source_save'])==manifest['source_save_sha256'],
        original_controller=digest(manifest['source_settings'])=='b42f2e4bd92867b301410e3a0fb4c12450394d2f43d9a2e0e855eb274648bf95')
    checks.update({str(Path(path).name):digest(path)==expected for path,expected in manifest['source_card_hashes'].items()});assert all(checks.values())
    metrics=[json.loads(line) for line in (folder/'updates.jsonl').read_text().splitlines()]
    prior=[json.loads(line) for line in (root/'derived/verification/parallel_ppo_zoo_curriculum_retry_20261130/training/updates.jsonl').read_text().splitlines()]
    keys=['step','policy_loss','value_loss','entropy','approx_kl','advantage_mean','advantage_std','td_error_abs_mean','rollout_return_mean']
    matches=[all(a[key]==b[key] for key in keys) for a,b in zip(metrics,prior)]
    prefix=next((i for i,value in enumerate(matches) if not value),len(matches))
    overlap=dict(compared_updates=len(matches),exact_prefix_updates=prefix,matching_updates=sum(matches),first_nonmatching_update=prefix+1 if prefix<len(matches) else None,fields=keys)
    (base/'prior_run_update_overlap.json').write_text(json.dumps(overlap,indent=2)+'\n')
    with (base/'learning_curve.csv').open('w',newline='') as stream:
        fields=['episode','worker','end_step','task_success','task_milestones','return_','steps','truncation_reason','player_health','player_virus_percent']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for i,episode in enumerate(episodes,1):
            row={key:episode.get(key) for key in fields};row.update(episode=i,task_milestones='|'.join(episode.get('task_milestones',[])));writer.writerow(row)
    with (base/'update_curve.csv').open('w',newline='') as stream:
        fields=['update','step','policy_loss','value_loss','entropy','approx_kl','explained_variance','collection_seconds','collection_decisions_per_second']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in metrics:writer.writerow({key:row.get(key) for key in fields})
    limits=['Final aggregate report failed on NumPy int64 metadata; report reconstructed from persisted learner artifacts',
        'Per-second aggregate resource samples and original pre/post base-config/reward-file hash table were not persisted and cannot be reconstructed',
        'Combined peak memory and minimum free RAM are unknown; learner guard summary is retained',
        'Transfer probe PID was not persisted; no PCSX2 process remained at recovery, and worker identities/ports were checked',
        'No frozen-policy evaluation; zero learned qualified exits']
    recovered=dict(status='stopped_early',recovered=True,recovery_limitations=limits,training_result=training,curriculum=progress,
        source_checkpoint=str(source_path),source_sha256=digest(source_path),stage='restaurant_exit',owned_processes=processes,
        all_workers_stopped=True,ports_closed=True,source_integrity_rechecked=checks,resources=training['storage_guard'])
    (base/'result.json').write_text(json.dumps(recovered,indent=2)+'\n')
    summary=dict(status='not_mastered',stage='restaurant_exit',target_episodes=100,episodes=32,qualified_exits=0,milestones=dict(counts),
        stop_reason='restaurant_exit_success_plateau',original_stop_reason=progress['stop_reason'],windows=progress['windows'],
        wall_seconds=training['wall_seconds'],decisions=training['steps_this_run'],ppo_updates=training['updates_this_run'],
        latest_checkpoint=str(folder/'last.pt'),latest_sha256=digest(folder/'last.pt'),latest_global_step=last['global_step'],latest_updates=last['updates'],
        best_training_window_checkpoint=str(folder/'best_training_window.pt'),best_global_step=best['global_step'],
        source_checkpoint=str(source_path),source_sha256=digest(source_path),source_pickup_policy_unchanged=True,
        shared_tensors_preserved_at_transfer=True,stage_contract_unchanged=True,observations=90,actions=7,
        actor_optimizer_moments_reset_for_transfer=True,all_workers_stopped=True,ports_closed=True,source_integrity_rechecked=checks,
        commit_limit_growth_bytes=training['storage_guard']['commit_limit_growth_bytes'],combined_peak_memory_gib=None,minimum_available_ram_gib=None,
        metadata_report_recovered=True,recovery_limitations=limits,whole_run_decisions_per_second=training['policy_decisions_per_second'],
        collection_decisions_per_second=training['steps_this_run']/training['collection_seconds'],
        failures=dict(Counter(e['truncation_reason'] or 'other' for e in episodes)),prior_run_overlap=overlap,frozen_evaluation=False)
    (base/'curriculum_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'documentation/parallel_curriculum_active.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
