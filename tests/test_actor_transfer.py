"""Actor transfer preserves the critic and rejects incompatible input contracts."""

import copy
from types import SimpleNamespace
import unittest

import torch

from tools.train_door_transfer import transfer_actor


class ActorTransferTests(unittest.TestCase):
    def fixture(self):
        agent = SimpleNamespace(actor=torch.nn.Linear(3, 2), critic=torch.nn.Linear(3, 1))
        source = torch.nn.Linear(3, 2)
        interface = dict(features=3, actions=['left', 'right'], learning_objective={'task': 'short'})
        saved = dict(interface=interface, agent={'actor.' + key: value.clone()
                                               for key, value in source.state_dict().items()})
        target = copy.deepcopy(interface)
        target['learning_objective'] = {'task': 'door'}
        return agent, source, saved, target

    def test_only_actor_parameters_are_loaded_across_new_objective(self):
        agent, source, saved, target = self.fixture()
        before = {key: value.clone() for key, value in agent.critic.state_dict().items()}
        transfer_actor(agent, saved, target)
        for key, value in source.state_dict().items():
            torch.testing.assert_close(agent.actor.state_dict()[key], value, rtol=0, atol=0)
        for key, value in before.items():
            torch.testing.assert_close(agent.critic.state_dict()[key], value, rtol=0, atol=0)

    def test_action_or_observation_mismatch_is_rejected(self):
        agent, _, saved, target = self.fixture()
        target['actions'] = ['right', 'left']
        with self.assertRaisesRegex(ValueError, 'contract mismatch'):
            transfer_actor(agent, saved, target)

    def test_nonfinite_actor_is_rejected_before_loading(self):
        agent, _, saved, target = self.fixture()
        saved['agent']['actor.weight'][0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            transfer_actor(agent, saved, target)


if __name__ == '__main__':
    unittest.main()
