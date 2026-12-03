"""Hold a live rollout fixed and test critic-induced actor gradient direction."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from gymnasium import spaces
import numpy as np
import torch

from tools.cleanrl_runtime import upstream_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads((args.root / 'training/run_config.json').read_text())
    with np.load(args.root / 'training/rollout_001.npz') as saved:
        data = {key: saved[key].copy() for key in saved.files}
    torch.manual_seed(1)
    boundary = SimpleNamespace(single_observation_space=spaces.Box(-np.inf, np.inf, (28,), np.float32),
                               single_action_space=spaces.Discrete(5))
    agent = upstream_module().Agent(boundary)
    obs = torch.as_tensor(data['observations'].reshape(-1, 28))
    actions = torch.as_tensor(data['actions']).long()
    reset = torch.tensor(config['reset_observation'], dtype=torch.float32)[None]
    indices = np.arange(len(obs))
    np.random.RandomState(1).shuffle(indices)
    result = dict(rollout='first stock live rollout', optimizer='infinitesimal gradient direction, not a training run',
                  limitation='Counterfactual zero-baseline GAE is not known true advantage; no multi-step performance claim')
    for name in ('advantages', 'zero_baseline_advantages'):
        advantages = torch.as_tensor(data[name].ravel())
        distribution = torch.distributions.Categorical(logits=agent.actor(obs))
        logprob = distribution.log_prob(actions)
        losses = []
        for start in range(0, len(indices), 32):
            selection = indices[start:start + 32]
            advantage = advantages[selection]
            normalized = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            losses.append(-(logprob[selection] * normalized).mean()
                          - .002 * distribution.entropy()[selection].mean())
        loss = torch.stack(losses).mean()
        parameters = tuple(agent.actor.parameters())
        policy_gradient = torch.autograd.grad(loss, parameters)
        reset_logprob = agent.actor(reset).log_softmax(-1)[0, 1]
        reset_gradient = torch.autograd.grad(reset_logprob, parameters)
        direction = -sum(float((left * right).sum())
                         for left, right in zip(policy_gradient, reset_gradient))
        result[name] = dict(reset_forward_logprob_direction=direction,
                            forward_preference='increases' if direction > 0 else 'decreases')
    (args.root / 'gradient_probe.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
