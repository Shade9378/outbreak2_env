"""Aggregate the door transfer experiment without launching the emulator."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def action_counts(root):
    groups = {}
    for path in root.glob('steps.jsonl*'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('kind') == 'policy_step':
                groups.setdefault(row['method'], Counter())[str(row['action'])] += 1
    return {name: dict(counts) for name, counts in groups.items()}


def temporal_credit(root, goals):
    rows = {}
    for path in root.glob('steps.jsonl*'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('kind') == 'policy_step':
                rows[row['step']] = row
    result = []
    for goal in goals:
        begin = goal['end_step'] - goal['episode_steps'] + 1
        weight = 1.
        total = base = cost = 0.
        for step in range(begin, goal['end_step'] + 1):
            row = rows[step]
            terms = row['info']['reward_terms']
            total += weight * row['reward']
            base += weight * terms['discounted_base']
            cost += weight * terms['navigation_cost']
            weight *= row['info']['transition_discount']
        result.append(dict(end_step=goal['end_step'], discounted_return=total,
            discounted_goal_contribution=base, discounted_running_cost=cost,
            discount_through_goal=weight,
            same_elapsed_discount_if_gamma_99=math.exp(math.log(.99) * goal['game_seconds']),
            caveat='Gamma comparison is an arithmetic counterfactual, not a trained-policy result; rollouts bootstrap across128-step boundaries'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--initial', type=Path, required=True)
    args = parser.parse_args()
    training = load(args.training / 'result.json')
    selection = load(args.evaluation / 'selection.json')
    final = load(args.evaluation / 'final/evaluation.json')
    initial = load(args.initial / 'evaluation.json')
    if any(data['status'] != 'complete' for data in (training, selection, final, initial)):
        raise RuntimeError('Incomplete phases cannot produce a completed experiment summary')
    if final['protocol']['learning_objective']['task'] != training['task']:
        raise RuntimeError('Frozen evaluation did not use the trained door objective')
    if final['protocol']['checkpoint_sha256'] != selection['selected']['sha256']:
        raise RuntimeError('Selected and evaluated policy hashes differ')
    episodes = [json.loads(line) for line in (args.training / 'training/episodes.jsonl').read_text().splitlines()]
    goals = []
    for row in episodes:
        if row['task_success']:
            start = row['end_step'] - row['steps']
            goals.append(dict(end_step=row['end_step'], episode_steps=row['steps'],
                game_seconds=(row['game_counter'] - row['episode_start_counter']) / 30,
                distance=row['task_best_distance'], health=row['player_health'],
                native_failure=row['failure'],
                optimizer_boundaries_crossed=(row['end_step'] - 1) // 128 - start // 128))
    result = dict(status='complete', training=training, training_goal_events=goals,
        runtime_storage_guard=load(args.training / 'training/summary.json')['storage_guard'],
        temporal_goal_credit=temporal_credit(args.training / 'training',goals),
        training_partial_episode_steps=training['training']['steps_this_run'] - episodes[-1]['end_step'],
        initial_aggregate=initial['aggregate'], screening=selection['screening'],
        selected=selection['selected'], final_aggregate=final['aggregate'],
        final_action_counts=action_counts(args.evaluation / 'final'),
        final_source_unchanged=final['source_unchanged'],
        source_actor_still_unchanged=hashlib.sha256(Path(training['source_checkpoint']).read_bytes()).hexdigest() == training['source_sha256'],
        success_definition=training['task']['success_definition'],
        caution='Arrival within180 units does not prove door opened/crossed; single-seed small trials do not establish reliable navigation')
    if 'extended_goal_check' in selection:
        extended = load(args.evaluation / 'extended_goal_check/evaluation.json')
        if extended['status'] != 'complete' or extended['protocol']['checkpoint_sha256'] != selection['selected']['sha256']:
            raise RuntimeError('Incomplete or mismatched extended probe')
        result['extended_goal_check'] = selection['extended_goal_check']
        result['extended_source_unchanged'] = extended['source_unchanged']
        result['extended_action_counts'] = action_counts(args.evaluation / 'extended_goal_check')
    result['frozen_task_arrivals'] = sum(row['task_success'] for row in final['episodes']) + sum(
        row['task_success'] for row in result.get('extended_goal_check',{}).get('episodes',[]))
    result['frozen_task_success_demonstrated'] = result['frozen_task_arrivals'] > 0
    result['artifact_logical_bytes'] = sum(path.stat().st_size for root in
        (args.training, args.evaluation, args.initial) for path in root.rglob('*') if path.is_file())
    (args.training / 'experiment.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ('training', 'extended_goal_check')}, indent=2))


if __name__ == '__main__':
    main()
