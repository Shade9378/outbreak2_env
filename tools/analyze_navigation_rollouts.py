"""Summarize captured live rollout credit without rerunning the emulator."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(root):
    rows = []
    for path in sorted((root / 'training').glob('rollout_*.npz')):
        with np.load(path) as data:
            actual = data['advantages'].ravel()
            zero = data['zero_baseline_advantages'].ravel()
            raw = data['raw_rewards'].ravel()
            actions = data['actions'].ravel()
            actual_centered = actual - actual.mean()
            zero_centered = zero - zero.mean()
            groups = {}
            for action in range(5):
                mask = actions == action
                if mask.any():
                    groups[str(action)] = dict(count=int(mask.sum()),
                        centered_advantage=float(actual_centered[mask].mean()),
                        centered_zero_baseline=float(zero_centered[mask].mean()))
            correlation = (float(np.corrcoef(actual, zero)[0, 1])
                           if actual.std() > 1e-10 and zero.std() > 1e-10 else None)
            rows.append(dict(rollout=path.name, has_goal=bool(raw.max() > .5),
                value_std=float(data['values'].std()), raw_reward_std=float(raw.std()),
                advantage_std=float(actual.std()), zero_baseline_std=float(zero.std()),
                critic_component_std=float((actual - zero).std()), correlation=correlation,
                sign_disagreement_fraction=float(np.mean(actual_centered * zero_centered < 0)),
                groups=groups))
    result = json.loads((root / 'result.json').read_text())
    evaluation = {}
    for method in ('sample', 'greedy', 'random'):
        episodes = [row for row in result['evaluation'] if row['method'] == method]
        evaluation[method] = dict(episodes=len(episodes),
            goals=sum(row['task_success'] for row in episodes),
            mean_closest_distance=float(np.mean([row['best_distance'] for row in episodes])),
            actions=np.sum([row['actions'] for row in episodes], axis=0).tolist())
    return dict(critic_initialization=result['critic_initialization'], training=result['training'],
                evaluation=evaluation, rollout_credit=rows,
                caveat='Zero-baseline GAE is a counterfactual, not true advantage; critic contribution is not automatically error')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = summarize(args.root)
    (args.root / 'credit_analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'rollout_credit'}, indent=2))
    print('first rollout', json.dumps(result['rollout_credit'][0]))


if __name__ == '__main__':
    main()
