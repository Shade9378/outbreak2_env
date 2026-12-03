"""Screen bounded retained door policies, then run separate frozen baseline trials."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from tools.storage_guard import StorageGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    guard = StorageGuard(args.output)
    guard.check(force=True)
    checkpoints = sorted(args.training.glob('candidate_*.pt'))
    if not checkpoints:
        checkpoints = [args.training / 'last.pt']
    if len(checkpoints) > 4 or any(not path.is_file() for path in checkpoints):
        raise ValueError('Require one to four existing retained/pinned checkpoints')
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(status='running', screening=[], selection_rule='goal success then closest distance; later checkpoint breaks ties',
                  selection_is_not_final_evaluation=True)

    def evaluate(checkpoint, output, screening, max_game_units=1350, episodes=3):
        guard.check(force=True)
        command = [sys.executable, str(Path(__file__).with_name('project.py')), 'tools.compare_live_policies',
            '--checkpoint', str(checkpoint), '--output', str(output), '--episodes', '1' if screening else str(episodes),
            '--max-decisions', '512', '--max-game-units', str(max_game_units), '--speed', '1',
            '--ppo-mode', 'argmax' if screening else 'both', '--max-seconds',
            '1000' if max_game_units>1350 else ('120' if screening else '600'),
            '--seed', '20261215' if screening else '20261206']
        if screening:
            command.append('--screening')
        subprocess.run(command, check=True)
        data = json.loads((output / 'evaluation.json').read_text())
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if data['status'] != 'complete' or data['protocol']['checkpoint_sha256'] != digest:
            raise RuntimeError('Incomplete evaluation or checkpoint hash mismatch')
        return data, digest

    try:
        for checkpoint in checkpoints:
            data, digest = evaluate(checkpoint, args.output / ('screen_' + checkpoint.stem), True)
            row = data['episodes'][0]
            result['screening'].append(dict(checkpoint=str(checkpoint), sha256=digest,
                task_success=row['task_success'], best_distance=row['best_distance'],
                game_seconds=row['game_seconds'], health=row['terminal_player_health']))
            (args.output / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')
        selected = max(enumerate(result['screening']), key=lambda pair: (
            pair[1]['task_success'], -pair[1]['best_distance'], pair[0]))[1]
        result['selected'] = selected
        data, _ = evaluate(Path(selected['checkpoint']), args.output / 'final', False)
        result['final_aggregate'] = data['aggregate']
        if not any(data['aggregate'][name]['task_successes'] for name in ('ppo_argmax','ppo_sample')):
            extended, _ = evaluate(Path(selected['checkpoint']), args.output / 'extended_goal_check', False, 9000, 1)
            result['extended_goal_check'] = dict(episodes=extended['episodes'],
                aggregate=extended['aggregate'],
                purpose='One trial/method full-horizon probe with its own matched random baseline; separate from45-second comparison',
                max_decisions=512, max_game_seconds=300)
        result['status'] = 'complete'
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        result['storage_guard'] = guard.report()
        (args.output / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({key: value for key, value in result.items() if key != 'storage_guard'}), flush=True)


if __name__ == '__main__':
    main()
