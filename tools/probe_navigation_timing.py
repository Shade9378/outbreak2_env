"""Replay a fixed policy prefix to measure speed-dependent live action jitter."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed, start_instance, stop_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    guard = StorageGuard(args.output)
    guard.check(force=True)
    args.output.mkdir(parents=True, exist_ok=False)
    saved = []
    for path in Path('derived/training/short_nav_20261126/training').glob('steps.jsonl*'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('kind') == 'policy_step' and row['step'] <= 32:
                saved.append(row)
    actions = [row['action'] for row in sorted(saved, key=lambda row: row['step'])]
    if len(actions) != 32:
        raise RuntimeError('Expected exactly32 recorded policy actions')
    manifest = json.loads(Path('derived/training/emulator/instance.json').read_text())
    originals = {key: hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()
                 for key in ('source_settings', 'source_save')}
    result = dict(status='running', actions=actions, used_for_training=False, speeds={})
    started = time.monotonic()
    process = env = None
    try:
        for speed in (1, 4, 100):
            process = start_instance(manifest, unlimited=configure_speed(manifest, speed))
            config = json.loads(Path(manifest['environment_config']).read_text())
            if config['reset']['slot'] != 3 or config.get('input_backend') != 'local_shared':
                raise ValueError('Require private local controller and slot3')
            config.update(pose_only=True, navigation_door_only=True,
                          interaction_clock='private_process_boundary_v1')
            config['learning_objective'] = dict(gamma=.95, reference_updates=30,
                potential_scale=0., task=json.loads(Path('data/tasks/short_forward_500.json').read_text()),
                navigation_reward='distance_cost_v1', navigation_cost_per_second=.001)
            env = make_factory(config, action_set='semantic', encoder='legacy')()
            trials = []
            for trial in range(3):
                env.reset()
                rows = []
                for action in actions:
                    guard.check()
                    if Path('STOP_POLICY').exists() or time.monotonic() - started > 180:
                        raise TimeoutError('Timing replay wall/operator limit')
                    obs, _, term, trunc, info = env.step(np.int64(action))
                    if term or trunc or info['diagnostics']['player_health'] != 2000:
                        raise RuntimeError('Unexpected ending/damage in timing replay')
                    rows.append(dict(action=action, elapsed=info['total_elapsed_updates'],
                        relative_a=float(obs[-7]) * 1000, relative_b=float(obs[-5]) * 1000,
                        heading=math.atan2(float(obs[-4]), float(obs[-3])),
                        distance=info['task_distance'], phases=info.get('semantic_phases')))
                trials.append(rows)
            gaps = [math.hypot(trials[i][step]['relative_a'] - trials[j][step]['relative_a'],
                               trials[i][step]['relative_b'] - trials[j][step]['relative_b'])
                    for step in range(32) for i, j in ((0, 1), (0, 2), (1, 2))]
            result['speeds'][str(speed)] = dict(trials=trials, mean_pairwise_position_gap=float(np.mean(gaps)),
                                               max_pairwise_position_gap=max(gaps))
            env.close()
            env = None
            stop_instance(process)
            process = None
        result['status'] = 'complete'
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if process is not None:
                stop_instance(process)
            result['source_unchanged'] = {
                key: hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() == digest
                for key, digest in originals.items()}
            result['storage_guard'] = guard.report()
            result['wall_seconds'] = time.monotonic() - started
            (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps(dict(status=result['status'], speeds={key: {
                field: value for field, value in data.items() if field != 'trials'}
                for key, data in result['speeds'].items()})), flush=True)


if __name__ == '__main__':
    main()
