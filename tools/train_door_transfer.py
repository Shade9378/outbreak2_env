"""Train pinned PPO on the door task using only a prior PPO actor initialization."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import torch

from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime, source
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed, start_instance, stop_instance


def transfer_actor(agent, saved, interface):
    expected = copy.deepcopy(saved['interface'])
    actual = copy.deepcopy(interface)
    expected.pop('learning_objective', None)
    actual.pop('learning_objective', None)
    if actual != expected:
        raise ValueError('Actor transfer action/observation/execution contract mismatch')
    state = {key[len('actor.'):]: value for key, value in saved['agent'].items()
             if key.startswith('actor.')}
    if not state or not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Actor transfer requires finite discrete actor parameters')
    agent.actor.load_state_dict(state, strict=True)


class DoorRuntime(Runtime):
    def __init__(self, *args, actor_source, **kwargs):
        self.actor_source = actor_source
        super().__init__(*args, **kwargs)

    def agent(self, cls, envs):
        agent = super().agent(cls, envs)
        transfer_actor(agent, self.actor_source, envs.env.interface)
        return agent

    def after_update(self, scope):
        super().after_update(scope)
        distances = [row['task_best_distance'] for row in self.episodes
                     if row.get('task_best_distance') is not None]
        progress = dict(decisions=self.interactions, updates=self.updates,
            episodes=len(self.episodes), task_goals=sum(row['task_success'] for row in self.episodes),
            best_distance=min(distances) if distances else None,
            elapsed_wall_seconds=time.monotonic() - self.started)
        (self.output / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
        if self.updates % 4 == 0:
            print(json.dumps(progress), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4096)
    parser.add_argument('--max-seconds', type=float, default=2400)
    args = parser.parse_args()
    if args.steps < 128 or args.steps > 8192 or args.steps % 128:
        parser.error('Use128..8192 decisions in multiples of128')
    guard = StorageGuard(args.output)
    guard.check(force=True)
    saved = torch.load(args.actor, map_location='cpu', weights_only=True)
    _, script, commit = source()
    if (saved['upstream_script'], saved['upstream_commit']) != (script, commit):
        raise ValueError('Actor transfer requires the same pinned CleanRL version')
    actor_hash = hashlib.sha256(args.actor.read_bytes()).hexdigest()
    manifest = json.loads(Path('derived/training/emulator/instance.json').read_text())
    originals = {key: hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()
                 for key in ('source_settings', 'source_save')}
    args.output.mkdir(parents=True, exist_ok=False)
    process = None
    result = dict(status='running', transfer='actor only', source_checkpoint=str(args.actor),
                  source_sha256=actor_hash, demonstrations=False, speed=1)
    try:
        if Path('STOP_POLICY').exists():
            raise RuntimeError('Operator stop marker present')
        process = start_instance(manifest, unlimited=configure_speed(manifest, 1))
        config = json.loads(Path(manifest['environment_config']).read_text())
        if config['reset']['slot'] != 3 or config.get('input_backend') != 'local_shared':
            raise ValueError('Require private local input and save3')
        config.update(pose_only=True, navigation_door_only=True,
                      interaction_clock='private_process_boundary_v1')
        task = json.loads(Path('data/tasks/restaurant_door.json').read_text())
        config['learning_objective'] = dict(gamma=.95, reference_updates=30,
            potential_scale=0., task=task, navigation_reward='distance_cost_v1',
            navigation_cost_per_second=.001)
        deadline = time.monotonic() + args.max_seconds
        factory = make_factory(config, action_set='semantic', encoder='legacy',
            stop_requested=lambda: Path('STOP_POLICY').exists() or time.monotonic() >= deadline)
        runtime = DoorRuntime(factory, args.output / 'training',
            dict(total_timesteps=args.steps, num_steps=128, num_minibatches=4, update_epochs=4,
                 learning_rate=.0003, gamma=.95, gae_lambda=.97, ent_coef=.002,
                 anneal_lr=False, seed=1, target_kl=None), device='cuda',
            actor_source=saved, max_seconds=args.max_seconds, stop_file=Path('STOP_POLICY'),
            checkpoint_updates=8, checkpoint_keep=3,
            run_config=dict(environment=config, action_set='semantic', observation_mode='state', history=4,
                actor_warm_start=dict(method='PPO actor transfer', source_checkpoint=str(args.actor),
                    source_sha256=actor_hash, source_objective=saved['configuration']['environment']['learning_objective'],
                    critic='fresh upstream stock initialization', optimizer='fresh Adam', demonstrations=False)))
        summary = runtime.run()
        result.update(status=summary['status'], training={key: summary[key] for key in (
            'steps_this_run', 'updates_this_run', 'wall_seconds', 'resource_stop_reason', 'logging')},
            task_goals=sum(row['task_success'] for row in summary['episodes']),
            episodes=len(summary['episodes']), task=task)
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if process is not None:
            stop_instance(process)
            result['private_process_stopped'] = process.poll() is not None
        result['source_unchanged'] = {
            key: hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() == digest
            for key, digest in originals.items()}
        result['actor_source_unchanged'] = hashlib.sha256(args.actor.read_bytes()).hexdigest() == actor_hash
        result['storage_guard'] = guard.report()
        (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({key: value for key, value in result.items() if key != 'storage_guard'}), flush=True)


if __name__ == '__main__':
    main()
