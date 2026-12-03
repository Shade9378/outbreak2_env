"""One-decision real-game learning diagnostic with isolated input and bounded logs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import gymnasium as gym
import numpy as np
import torch

from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime, upstream_module
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed, start_instance, stop_instance


class OneDecisionEnv(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.interface = dict(env.interface, diagnostic_episode='one_decision_live_v1')

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if truncated or info.get('failure'):
            raise RuntimeError('Unexpected game failure/truncation in one-decision diagnostic')
        if info['diagnostics']['player_health'] != 2000:
            raise RuntimeError('One-decision diagnostic health guard')
        return observation, reward, True, False, dict(info, diagnostic_terminal=True)


class CreditRuntime(Runtime):
    def advantages(self, *args):
        advantages, returns = super().advantages(*args)
        actions = self.namespace['actions'].flatten().long()
        rewards, values = args[:2]
        groups = {}
        for action in range(5):
            mask = actions == action
            if mask.any():
                groups[str(action)] = dict(
                    count=int(mask.sum()),
                    reward=float(rewards.flatten()[mask].mean()),
                    advantage=float(advantages.flatten()[mask].mean()),
                    value=float(values.flatten()[mask].mean()),
                )
        self.action_credit = groups
        return advantages, returns

    def after_update(self, scope):
        with torch.no_grad():
            probabilities = scope['agent'].actor(scope['b_obs'][:1]).softmax(-1)[0].tolist()
        self.event(dict(kind='action_credit', step=self.interactions,
                        groups=self.action_credit, probabilities=probabilities))
        super().after_update(scope)


def evaluate(agent, env, guard, check, trials):
    rng = np.random.default_rng(20261202)
    rows = []
    for trial in range(trials):
        for method in ('sample', 'greedy', 'random'):
            check()
            observation, _ = env.reset()
            device = next(agent.parameters()).device
            with torch.no_grad():
                logits = agent.actor(torch.as_tensor(observation[None], device=device))
                probabilities = logits.softmax(-1)[0].tolist()
                if method == 'sample':
                    action = int(torch.distributions.Categorical(logits=logits).sample().item())
                elif method == 'greedy':
                    action = int(logits.argmax(1).item())
                else:
                    action = int(rng.integers(5))
            _, reward, _, _, info = env.step(np.int64(action))
            rows.append(dict(method=method, trial=trial, action=action, reward=reward,
                             distance=info['task_distance'], task_success=info['task_success'],
                             forward_probability=probabilities[1]))
            guard.check()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1024)
    args = parser.parse_args()
    if args.steps < 128 or args.steps > 4096 or args.steps % 128:
        parser.error('Use128..4096 decisions in multiples of128')
    guard = StorageGuard(args.output)
    guard.check(force=True)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path('derived/training/emulator/instance.json').read_text())
    originals = {key: hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()
                 for key in ('source_settings', 'source_save')}
    angle = 5376 * 2 * math.pi / 65536
    task = dict(kind='reach_location', name='one_decision_forward_90', room='0400300',
                position=[11912 + 90 * math.sin(angle), 11109 + 90 * math.cos(angle)],
                radius=65, horizon=128, distance_scale=4000)
    process = env = runtime = None
    result = dict(status='running', synthetic=False, diagnostic=True, task=task,
                  not_original_navigation_task=True)
    started = time.monotonic()

    def check():
        guard.check()
        if Path('STOP_POLICY').exists() or time.monotonic() - started > 600:
            raise TimeoutError('Live one-decision diagnostic budget/stop marker')

    try:
        check()
        process = start_instance(manifest, unlimited=configure_speed(manifest, 100))
        config = json.loads(Path(manifest['environment_config']).read_text())
        if config['reset']['slot'] != 3 or config.get('input_backend') != 'local_shared':
            raise ValueError('Require private local input and slot3')
        config.update(pose_only=True, navigation_door_only=True,
                      interaction_clock='private_process_boundary_v1')
        config['learning_objective'] = dict(gamma=.95, reference_updates=30,
            potential_scale=0., task=task, navigation_reward='distance_cost_v1',
            navigation_cost_per_second=.001)
        factory = make_factory(config, action_set='semantic', encoder='legacy',
                               stop_requested=lambda: Path('STOP_POLICY').exists())
        env = OneDecisionEnv(factory())
        calibration = []
        for trial in range(3):
            for action in range(5):
                check()
                env.reset()
                _, reward, _, _, info = env.step(np.int64(action))
                row = dict(trial=trial, action=action, reward=reward,
                           distance=info['task_distance'], task_success=info['task_success'])
                calibration.append(row)
                if info['task_success'] != (action == 1):
                    raise RuntimeError('Physical one-decision action/reward control failed')
        result['calibration'] = calibration
        torch.set_num_threads(1)
        torch.manual_seed(1)
        initial = upstream_module().Agent(SimpleNamespace(
            single_observation_space=env.observation_space, single_action_space=env.action_space))
        result['before'] = evaluate(initial, env, guard, check, 10)
        del initial
        env.close()
        env = None
        runtime = CreditRuntime(lambda: OneDecisionEnv(factory()), args.output / 'training',
            dict(total_timesteps=args.steps, num_steps=128, num_minibatches=4, update_epochs=4,
                 learning_rate=.0003, gamma=.95, gae_lambda=.97, ent_coef=.002,
                 anneal_lr=False, seed=1), device='cuda', max_seconds=480,
            run_config=dict(environment=config, diagnostic='one_decision_live_v1'))
        summary = runtime.run()
        result['training'] = {key: summary[key] for key in (
            'status', 'steps_this_run', 'updates_this_run', 'resource_stop_reason', 'wall_seconds')}
        if summary['status'] != 'complete':
            raise RuntimeError('Diagnostic training did not complete')
        check()
        env = OneDecisionEnv(factory())
        result['after'] = evaluate(runtime.namespace['agent'], env, guard, check, 20)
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
                result['private_process_stopped'] = process.poll() is not None
            result['source_unchanged'] = {
                key: hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() == digest
                for key, digest in originals.items()}
            result['storage_guard'] = guard.report()
            result['wall_seconds'] = time.monotonic() - started
            (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({key: value for key, value in result.items()
                              if key not in ('before', 'after', 'storage_guard')}), flush=True)


if __name__ == '__main__':
    main()
