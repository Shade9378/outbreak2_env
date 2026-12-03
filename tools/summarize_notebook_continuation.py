"""Aggregate completed continuation chunks without calling training rates mastery."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    report=json.loads((a.directory/'continuation.json').read_text());rows=[];windows=[];checks=[]
    for chunk in report['chunks']:
        directory=Path(chunk['directory']);result=json.loads((directory/'result.json').read_text())
        group=[json.loads(s) for s in (directory/'training/milestone_episodes.jsonl').read_text().splitlines()]
        for row in group:rows.append(dict(row,global_episode=len(rows)+1,chunk=directory.name))
        windows.append(dict(chunk=directory.name,episodes=len(group),entries=sum('restaurant_entry' in r['milestones'] for r in group),
            pickups=sum(r['task_success'] for r in group),mean_return=sum(r['return_'] for r in group)/len(group)))
        checks.append(result['restore_verified'] and result['private_process_stopped'] and result['checkpoint_source_unchanged']
            and all(result['source_unchanged'].values()) and result['training']['resource_stop_reason'] is None)
    if not rows:raise ValueError('No completed chunks')
    fields=['episode','chunk','return','decisions','restaurant_entry','notebook_acquired','hp','virus_percent','end_step']
    with (a.directory/'learning_curve.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in rows:writer.writerow(dict(episode=r['global_episode'],chunk=r['chunk'],**{'return':r['return_']},decisions=r['steps'],
            restaurant_entry=int('restaurant_entry' in r['milestones']),notebook_acquired=int(r['task_success']),hp=r['player_health'],
            virus_percent=r['player_virus_percent'],end_step=r['end_step']))
    (a.directory/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=dict(episodes=len(rows),entries=sum('restaurant_entry' in r['milestones'] for r in rows),pickups=sum(r['task_success'] for r in rows),
        windows=windows,completed_chunk_checks_passed=all(checks),stop_reason=report.get('stop_reason'),
        new_decisions=sum(c['training']['steps_this_run'] for c in report['chunks']),new_updates=sum(c['training']['updates_this_run'] for c in report['chunks']),
        minimum_health=min(r['player_health'] for r in rows),source_checkpoint_unchanged=report.get('source_checkpoint_unchanged'),
        reward_files_unchanged=report.get('reward_files_unchanged'),private_settings_restored=report.get('private_settings_restored'),
        limitation='Changing-policy training episodes; no frozen mastery or held-out improvement claim')
    (a.directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
