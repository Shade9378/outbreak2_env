import copy
import unittest
from src.environment.semantic_actions import catalog
from tools.interface_compatibility import inventory_refresh_compatible,INVENTORY_REFRESH_FIELDS


class InterfaceCompatibilityTests(unittest.TestCase):
    def test_only_audited_bearing_fingerprints_are_compatible(self):
        from tools.interface_compatibility import bearing_refresh_compatible,BEARING_EQUIVALENT_HASHES
        hashes=sorted(BEARING_EQUIVALENT_HASHES)
        old=dict(action_count=5,features=90,notebook_bearing=dict(version='target_bearing_v1',fields=['sin','cos'],source_sha256=hashes[0]))
        new=copy.deepcopy(old);new['notebook_bearing']['source_sha256']=hashes[1]
        self.assertTrue(bearing_refresh_compatible(old,new))
        for changed in ('hash','features','actions','fields'):
            bad=copy.deepcopy(new)
            if changed=='hash':bad['notebook_bearing']['source_sha256']='unaudited'
            elif changed=='features':bad['features']=91
            elif changed=='actions':bad['action_count']=7
            else:bad['notebook_bearing']['fields'].reverse()
            self.assertFalse(bearing_refresh_compatible(old,bad))

    def test_audited_bearing_update_resumes_real_cleanrl_checkpoint(self):
        from pathlib import Path
        import tempfile
        from tools.cleanrl_env import make_factory
        from tools.cleanrl_runtime import Runtime
        from tools.interface_compatibility import BEARING_EQUIVALENT_HASHES
        hashes=sorted(BEARING_EQUIVALENT_HASHES)
        def factory(fingerprint):
            def create():
                env=make_factory(dict(action_mode='tank'),synthetic=True,action_set='semantic')()
                env.interface['notebook_bearing']=dict(version='target_bearing_v1',fields=['sin','cos'],source_sha256=fingerprint)
                return env
            return create
        options=dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Runtime(factory(hashes[0]),root/'old',options,synthetic=True,device='cpu').run()
            runtime=Runtime(factory(hashes[1]),root/'new',options,synthetic=True,device='cpu',resume=root/'old/last.pt')
            self.assertEqual(runtime.run()['updates_this_run'],2)
            self.assertIn('target-bearing',runtime.run_config['interface_migration']['reason'])

    def test_only_inventory_refresh_additions_are_accepted(self):
        current=dict(features=10,action_catalog=catalog())
        previous=copy.deepcopy(current)
        for key in INVENTORY_REFRESH_FIELDS:previous['action_catalog']['execution'].pop(key)
        previous['action_catalog']['sha256']='prior-recorded-hash'
        self.assertTrue(inventory_refresh_compatible(previous,current))
        wrong=copy.deepcopy(current);wrong['features']=11
        self.assertFalse(inventory_refresh_compatible(previous,wrong))
        wrong=copy.deepcopy(current);wrong['action_catalog']['actions'].reverse()
        self.assertFalse(inventory_refresh_compatible(previous,wrong))
        wrong=copy.deepcopy(current);wrong['action_catalog']['execution']['edge_neutral_updates']=99
        self.assertFalse(inventory_refresh_compatible(previous,wrong))
