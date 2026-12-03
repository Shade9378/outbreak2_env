"""check that real outcome rewards was included in completed PPO updates"""
import argparse
import hashlib
import json
from pathlib import Path
import math


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();summary=json.loads((a.run/'summary.json').read_text())
    config=json.loads((a.run/'run_config.json').read_text())
    effective=config['environment']['env']
    if effective['reward_mode']!='outcome':raise AssertionError('Pilot did not use outcome reward')
    rows=[json.loads(line) for line in (a.run/'steps.jsonl').read_text().splitlines()]
    updates=[json.loads(line) for line in (a.run/'updates.jsonl').read_text().splitlines()]
    if summary['status']!='complete':raise AssertionError('Pilot did not complete')
    if any(r['kind']=='rejected_policy_step' for r in rows):raise AssertionError('Rejected policy transition')
    if not all(math.isfinite(v) for r in updates for v in r.values()):raise AssertionError('Nonfinite optimizer metric')
    terminals=[]
    rollout=config['arguments']['num_steps']
    for row in rows:
        if row['kind']!='policy_step':continue
        info=row['info'];expected=0.
        if row['terminated']:
            if info['success']==info['failure']:raise AssertionError('Ambiguous outcome')
            if not info['diagnostics']['terminal_signals_verified']:raise AssertionError('Unverified outcome')
            expected=1. if info['success'] else -1.
            update=next((u for u in updates if u['step']-rollout<row['step']<=u['step']),None)
            terminals.append(dict(step=row['step'],reward=row['reward'],failure=info['failure'],
                                  success=info['success'],processed_update=update['update'] if update else None))
        if row['reward']!=expected:raise AssertionError('Observed reward differs from objective')
    if not any(t['reward']==-1. and t['processed_update'] is not None for t in terminals):
        raise AssertionError('No real failure penalty included in a completed PPO update')
    baseline=json.loads(Path('derived/runtime/outcome_reward_config_baseline.json').read_text())
    default=Path(baseline['source'])
    unchanged=hashlib.sha256(default.read_bytes()).hexdigest()==baseline['sha256']
    if not unchanged:raise AssertionError('Default score environment config changed')
    report=dict(status='passed',objective='outcome',terminal_rewards=terminals,
        live_failure_penalty_verified=True,nonzero_signal_trained=True,
        live_success_verified=any(t['success'] for t in terminals),default_score_config_unchanged=unchanged,
        steps=summary['steps_this_run'],ppo_updates=summary['updates_this_run'],
        gameplay_improvement_verified=False)
    (a.run/'outcome_reward_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
