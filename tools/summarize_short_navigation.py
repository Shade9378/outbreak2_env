"""Aggregate the bounded short-navigation experiment without running the game."""

import collections
import hashlib
import json
from pathlib import Path


def main():
    root = Path('derived/training/short_nav_20261126')
    load = lambda path: json.loads(path.read_text())
    training = load(root / 'training/summary.json')
    evaluations = {}
    for name in ('evaluation', 'initial_evaluation'):
        data = load(root / name / 'evaluation.json')
        counts = collections.defaultdict(collections.Counter)
        for path in (root / name).glob('steps.jsonl*'):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row.get('kind') == 'policy_step':
                    counts[row['method']][row['info']['semantic_name']] += 1
        groups = {}
        for method, aggregate in data['aggregate'].items():
            rows = [row for row in data['episodes'] if row['method'] == method]
            groups[method] = dict(
                **aggregate,
                mean_closest_distance=sum(row['best_distance'] for row in rows) / len(rows),
                actions=dict(counts[method]),
                terminal_health=[row['terminal_player_health'] for row in rows],
            )
        evaluations[name] = dict(status=data['status'], groups=groups,
                                 source_unchanged=data['source_unchanged'])
    probes = load(Path('derived/verification/ppo_learning_probe_20261126/probes.json'))
    probe_summary = {}
    for name, data in probes['results'].items():
        probe_summary[name] = dict(
            status=data['training_status'], synthetic=True,
            forward_probability_before=data['before']['initial_state_probabilities'][1],
            forward_probability_after=data['after']['initial_state_probabilities'][1],
            limitation='Probability improvement, not greedy success improvement; initial greedy already solves these probes',
        )
    snapshot = load(Path('documentation/short_nav_source_snapshot_20261126.json'))
    unchanged = {name: hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
                 for name, row in snapshot.items()}
    successes = [row for row in training['episodes'] if row['task_success']]
    result = dict(
        task=load(Path('data/tasks/short_forward_500.json')),
        training=dict(status=training['status'], decisions=training['steps_this_run'],
                      updates=training['updates_this_run'], episodes=len(training['episodes']),
                      task_successes=len(successes), wall_seconds=training['wall_seconds'],
                      device=training['device'], resource_stop_reason=training['resource_stop_reason'],
                      goal_steps=[row['end_step'] for row in successes]),
        evaluation=evaluations, synthetic_probes=probe_summary, source_unchanged=unchanged,
        conclusion='Live training did not retain successful navigation; basic synthetic PPO learning gates passed',
        next_test='One-decision live navigation bandit to separate real bridge/reward learning from multi-step task difficulty',
    )
    (root / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
