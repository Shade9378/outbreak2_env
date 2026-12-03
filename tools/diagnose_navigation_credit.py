"""Bounded live critic-initialization control with reproducible rollout diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed, start_instance, stop_instance


class CreditDiagnosticRuntime(Runtime):
    def agent(self, cls, envs):
        agent = super().agent(cls, envs)
        if self.run_config['critic_initialization'] == 'zero':
            torch.nn.init.zeros_(agent.critic[-1].weight)
            torch.nn.init.zeros_(agent.critic[-1].bias)
        return agent

    def before_rollout(self, *args):
        self.raw_rewards = []
        return super().before_rollout(*args)

    def bootstrap_truncations(self, agent, device, reward, terminations, truncations, infos):
        self.raw_rewards.append(float(reward[0]))
        return super().bootstrap_truncations(agent, device, reward, terminations, truncations, infos)

    def advantages(self, rewards, values, dones, next_value, next_done):
        advantages, returns = super().advantages(rewards, values, dones, next_value, next_done)
        diagnostics = self.credit_diagnostics.copy()
        raw_rewards = torch.as_tensor(self.raw_rewards, device=rewards.device,
                                      dtype=rewards.dtype).reshape_as(rewards)
        zero_advantages, _ = super().advantages(
            raw_rewards, torch.zeros_like(values), dones, torch.zeros_like(next_value), next_done)
        self.credit_diagnostics = diagnostics
        actions = self.namespace['actions'].flatten().long()
        groups = {}
        for action in range(5):
            mask = actions == action
            if mask.any():
                groups[str(action)] = dict(count=int(mask.sum()),
                    advantage=float(advantages.flatten()[mask].mean()),
                    zero_baseline_advantage=float(zero_advantages.flatten()[mask].mean()),
                    reward=float(rewards.flatten()[mask].mean()))
        self.action_credit = groups
        arrays = dict(observations=self.namespace['obs'].detach().cpu().numpy(),
            actions=actions.cpu().numpy(), rewards=rewards.cpu().numpy(),
            raw_rewards=raw_rewards.cpu().numpy(),
            values=values.cpu().numpy(), dones=dones.cpu().numpy(),
            next_value=next_value.cpu().numpy(), next_done=next_done.cpu().numpy(),
            discounts=np.array(self.transition_discounts),
            lambda_powers=np.array(self.transition_lambda_powers),
            advantages=advantages.cpu().numpy(), zero_baseline_advantages=zero_advantages.cpu().numpy())
        np.savez_compressed(self.output / f'rollout_{self.updates + 1:03d}.npz', **arrays)
        return advantages, returns

    def after_update(self, scope):
        obs = torch.as_tensor(self.run_config['reset_observation'],
                              dtype=torch.float32, device=scope['b_obs'].device)[None]
        with torch.no_grad():
            probabilities = scope['agent'].actor(obs).softmax(-1)[0].tolist()
        self.event(dict(kind='action_credit', step=self.interactions,
                        groups=self.action_credit, reset_probabilities=probabilities))
        super().after_update(scope)


def evaluate(agent, env, check):
    rng = np.random.default_rng(20261203)
    device = next(agent.parameters()).device
    rows = []
    for trial in range(5):
        for method in ('sample', 'greedy', 'random'):
            check()
            obs, info = env.reset()
            start = info['game_counter']
            counts = [0] * 5
            for step in range(128):
                check()
                if method == 'random':
                    action = int(rng.integers(5))
                else:
                    with torch.no_grad():
                        logits = agent.actor(torch.as_tensor(obs[None], device=device))
                        action = int((logits.argmax(1) if method == 'greedy' else
                            torch.distributions.Categorical(logits=logits).sample()).item())
                counts[action] += 1
                obs, _, term, trunc, info = env.step(np.int64(action))
                if term or trunc or info['game_counter'] - start >= 900:
                    break
            rows.append(dict(method=method, trial=trial, task_success=info['task_success'],
                best_distance=info['task_best_distance'], decisions=step + 1,
                health=info['diagnostics']['player_health'], actions=counts))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--critic', choices=('stock', 'zero'), required=True)
    parser.add_argument('--steps', type=int, default=4096)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--checkpoint-updates', type=int, default=0)
    parser.add_argument('--checkpoint-keep', type=int, default=3)
    args = parser.parse_args()
    if args.steps < 128 or args.steps > 8192 or args.steps % 128:
        parser.error('Use128..8192 decisions in multiples of128')
    guard = StorageGuard(args.output)
    guard.check(force=True)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path('derived/training/emulator/instance.json').read_text())
    originals = {key: hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()
                 for key in ('source_settings', 'source_save')}
    process = env = None
    result = dict(status='running', critic_initialization=args.critic, diagnostic=True)
    if args.resume:
        result['resume_checkpoint'] = str(args.resume)
        result['resume_sha256'] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
    started = time.monotonic()

    def check():
        guard.check()
        if Path('STOP_POLICY').exists() or time.monotonic() - started > 600:
            raise TimeoutError('Credit diagnostic budget/stop marker')

    try:
        check()
        process = start_instance(manifest, unlimited=configure_speed(manifest, 100))
        config = json.loads(Path(manifest['environment_config']).read_text())
        if config['reset']['slot'] != 3 or config.get('input_backend') != 'local_shared':
            raise ValueError('Require private local controller and slot3')
        config.update(pose_only=True, navigation_door_only=True,
                      interaction_clock='private_process_boundary_v1')
        config['learning_objective'] = dict(gamma=.95, reference_updates=30,
            potential_scale=0., task=json.loads(Path('data/tasks/short_forward_500.json').read_text()),
            navigation_reward='distance_cost_v1', navigation_cost_per_second=.001)
        factory = make_factory(config, action_set='semantic', encoder='legacy',
                               stop_requested=lambda: Path('STOP_POLICY').exists())
        env = factory()
        reset_observation, _ = env.reset()
        env.close()
        env = None
        runtime = CreditDiagnosticRuntime(factory, args.output / 'training',
            dict(total_timesteps=args.steps, num_steps=128, num_minibatches=4, update_epochs=4,
                 learning_rate=.0003, gamma=.95, gae_lambda=.97, ent_coef=.002,
                 anneal_lr=False, seed=1, target_kl=None), device='cuda', max_seconds=480,
            resume=args.resume, checkpoint_updates=args.checkpoint_updates,
            checkpoint_keep=args.checkpoint_keep,
            run_config=dict(environment=config, action_set='semantic', observation_mode='state', history=4,
                            critic_initialization=args.critic,
                            reset_observation=reset_observation.tolist()))
        summary = runtime.run()
        result['training'] = {key: summary[key] for key in (
            'status', 'steps_this_run', 'updates_this_run', 'resource_stop_reason', 'wall_seconds')}
        result['training']['task_successes'] = sum(row['task_success'] for row in summary['episodes'])
        result['training']['episodes'] = len(summary['episodes'])
        result['training']['retained_candidates'] = summary['logging']['retained_candidates']
        result['checkpoint_sha256'] = hashlib.sha256((args.output / 'training/last.pt').read_bytes()).hexdigest()
        if summary['status'] != 'complete':
            raise RuntimeError('Credit diagnostic training did not complete')
        env = factory()
        result['evaluation'] = evaluate(runtime.namespace['agent'], env, check)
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
            (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            print(json.dumps({key: value for key, value in result.items()
                              if key not in ('evaluation', 'storage_guard')}), flush=True)


if __name__ == '__main__':
    main()
