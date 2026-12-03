"""The explicit objective migration preserves learned tensors and rejects other changes."""
import copy
import unittest
import torch
from tools.train_restaurant_entry import migrate


class EntryCheckpointTransferTests(unittest.TestCase):
    def fixture(self):
        objective=dict(gamma=.995,task=dict(room='0400300',success_room='0400100',
            position=[13190,14700],radius=180,horizon=512,distance_scale=4000))
        old=dict(env=dict(reward_mode='zero'),learning_objective=objective)
        saved=dict(configuration=dict(environment=old),interface=dict(shape=[72],learning_objective=copy.deepcopy(objective)),
            agent={'actor':torch.tensor([1.,2.])},optimizer=dict(state={0:{'exp_avg':torch.tensor([.5])}}),
            global_step=22400,updates=175)
        config=copy.deepcopy(old);config['learning_objective']['task']['success_mode']='room_entry'
        config['navigation_setup']=dict(version='private_navigation_ablation_v1',documents='joseph_only',
            document_evidence=dict(path='fixture',sha256='fixture'))
        return saved,config

    def test_weights_optimizer_and_counters_remain_unchanged(self):
        saved,config=self.fixture();result=migrate(saved,config,'source.pt','source-hash')
        self.assertTrue(torch.equal(result['agent']['actor'],saved['agent']['actor']))
        self.assertTrue(torch.equal(result['optimizer']['state'][0]['exp_avg'],saved['optimizer']['state'][0]['exp_avg']))
        self.assertEqual((result['global_step'],result['updates']),(22400,175))
        self.assertNotIn('success_mode',saved['configuration']['environment']['learning_objective']['task'])
        self.assertEqual(result['configuration']['curriculum_transfer']['source_sha256'],'source-hash')
        self.assertEqual(result['interface']['learning_objective']['task']['success_mode'],'room_entry')

    def test_other_targets_and_unverified_setup_are_rejected(self):
        for key,value in [('position',[0,0]),('success_room','0400200')]:
            saved,config=self.fixture();config['learning_objective']['task'][key]=value
            with self.assertRaises(ValueError):migrate(saved,config,'source.pt','hash')
        saved,config=self.fixture();config['navigation_setup'].pop('document_evidence')
        with self.assertRaises(ValueError):migrate(saved,config,'source.pt','hash')


if __name__=='__main__':unittest.main()
