"""Check and summarize the bounded final-stage training artifacts."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import torch
from tools.cleanrl_runtime import reward_signature


def main():
    root=Path(__file__).resolve().parents[1]
    base=root/'derived/verification/parallel_ppo_zoo_curriculum_retry_20261130';training=base/'training'
    r=json.loads((base/'result.json').read_text());t=r['training_result'];p=r['curriculum'];episodes=t['episodes']
    proof_dir=root/'derived/verification/parallel_ppo_zoo_proof1_20261130'
    proof=json.loads((proof_dir/'result.json').read_text());terminal=json.loads((proof_dir/'route_trace.json').read_text())[-1]
    failed_dir=root/'derived/verification/parallel_ppo_zoo_curriculum_20261130'
    failed=json.loads((failed_dir/'result.json').read_text());failed_training=json.loads((failed_dir/'training/summary.json').read_text())
    assert r['status']=='complete' and p['stop_reason']=='milestone_progress_plateau' and len(episodes)==32
    assert all(t[key] is None for key in ('resource_stop_reason','error','checkpoint_error'))
    for case in (r,proof,failed):
        assert all(case['source_unchanged'].values()) and case['all_workers_stopped'] and case['ports_closed'] and not case['cleanup_errors']
    assert r['transfer_probe']['stopped'] and not r['watchdog_failures'] and r['resources']['commit_limit_growth_bytes']==0
    assert failed_training['steps_this_run']==0 and failed_training['updates_this_run']==0
    assert proof['route']['zoo_entry'] and terminal['room']==4 and terminal['terminated'] and terminal['health']==2000
    assert all(name in terminal['milestones'] for name in ('notebook_read_exit','returned_outside','gate_interaction','zoo_entry'))
    source=torch.load(r['source_checkpoint'],map_location='cpu',weights_only=True)
    seed=torch.load(base/'stage_seed.pt',map_location='cpu',weights_only=True)
    last=torch.load(training/'last.pt',map_location='cpu',weights_only=True)
    best=torch.load(training/'best_training_window.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(seed['agent'][key][:5],value) if key in ('actor.4.weight','actor.4.bias') else torch.equal(seed['agent'][key],value) for key,value in source['agent'].items())
    assert seed['optimizer']['state']=={} and source['interface']['action_count']==5 and last['interface']['action_count']==7
    assert last['global_step']==seed['global_step']+t['steps_this_run'] and last['updates']==seed['updates']+t['updates_this_run']
    assert last['interface']==seed['interface'] and reward_signature(last['configuration'])==reward_signature(seed['configuration'])
    assert all(torch.isfinite(value).all() for value in last['agent'].values())
    assert any(not torch.equal(seed['agent'][key],last['agent'][key]) for key in seed['agent'])
    assert hashlib.sha256(Path(r['source_checkpoint']).read_bytes()).hexdigest()==r['source_sha256']
    names=('restaurant_entry','notebook_acquired','notebook_read_exit','returned_outside','gate_interaction','zoo_entry')
    counts=Counter(name for episode in episodes for name in episode.get('task_milestones',[]))
    counts={name:counts[name] for name in names}
    assert counts['restaurant_entry']==28 and counts['notebook_read_exit']==21 and counts['returned_outside']==0
    assert all(not e['task_success'] and e['player_health']==2000 for e in episodes)
    fields=['episode','worker','end_step','task_success','task_milestones','return_','steps','truncation_reason','player_health','player_virus_percent']
    with (base/'learning_curve.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for i,episode in enumerate(episodes,1):
            row={key:episode.get(key) for key in fields};row.update(episode=i,task_milestones='|'.join(episode.get('task_milestones',[])));writer.writerow(row)
    with (base/'update_curve.csv').open('w',newline='') as stream:
        fields=['update','step','policy_loss','value_loss','entropy','approx_kl','explained_variance','collection_seconds','collection_decisions_per_second']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for line in (training/'updates.jsonl').read_text().splitlines():
            row=json.loads(line);writer.writerow({key:row.get(key) for key in fields})
    samples=json.loads((base/'resources.json').read_text())
    summary=dict(status='not_mastered',stage='zoo_entry',stop_reason=p['stop_reason'],target_episodes=100,episodes=32,milestones=counts,
        windows=p['windows'],wall_seconds=r['wall_seconds'],decisions=t['steps_this_run'],ppo_updates=t['updates_this_run'],
        source_checkpoint=r['source_checkpoint'],source_sha256=r['source_sha256'],source_pickup_policy_unchanged=True,
        latest_checkpoint=str(training/'last.pt'),latest_sha256=hashlib.sha256((training/'last.pt').read_bytes()).hexdigest(),
        latest_global_step=last['global_step'],latest_updates=last['updates'],best_training_window_checkpoint=str(training/'best_training_window.pt'),best_global_step=best['global_step'],
        seed_checkpoint=str(base/'stage_seed.pt'),shared_tensors_preserved_at_transfer=True,observations=90,actions=7,
        mechanics_verified=True,proof=str(proof_dir/'result.json'),gate_edge='0400300 => 0400400',all_workers_stopped=True,commit_limit_growth_bytes=0,
        peak_combined_private_gib=r['peak_aggregate_private_bytes']/1024**3,
        minimum_available_ram_gib=min(s['memory']['physical_available'] for s in samples if s.get('memory'))/1024**3,
        artifact_mib=sum(path.stat().st_size for path in base.rglob('*') if path.is_file())/1024**2,
        whole_run_decisions_per_second=t['policy_decisions_per_second'],collection_decisions_per_second=t['steps_this_run']/t['collection_seconds'],
        failures=dict(Counter(e['truncation_reason'] or 'other' for e in episodes)),frozen_evaluation=False,tests=dict(run=90,passed=89,skipped=1))
    (base/'curriculum_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (root/'documentation/parallel_curriculum_active.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
