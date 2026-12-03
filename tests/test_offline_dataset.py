import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from tests.test_learning_pipeline import recording,binding,scenario
from src.data_pipeline.demonstrations import export_session
from src.data_pipeline.offline_dataset import load_exports,replay_buffer,sha256
from tools.evaluate_offline import validate_interface,validate_reward
from src.environment.synthetic import SyntheticEnv
from src.environment.cleanrl_adapter import CleanRLActionEnv,CleanRLObservationEnv


class OfflineDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def export(self,name='one',mode='tank',identity=1):
        source=recording(self.root,name,identity=identity)
        target=self.root/(name+'_export')
        export_session(source,target,binding(mode),scenario(),dict(verified=True,outcome='failure',end_ns=800_000_000))
        return target

    def rewrite(self,path,change):
        with np.load(path/'transitions.npz') as archive:a={k:archive[k] for k in archive.files}
        change(a);np.savez_compressed(path/'transitions.npz',**a)
        m=json.loads((path/'manifest.json').read_text());m['transitions_sha256']=sha256(path/'transitions.npz')
        (path/'manifest.json').write_text(json.dumps(m))

    def test_codec_history_and_terminal_preserved(self):
        path=self.export();data=load_exports([path],history=2)
        self.assertEqual(data.interface['action_count'],2304)
        self.assertEqual(data.actions.shape,(4,1));self.assertEqual(data.terminals.tolist(),[False,False,False,True])
        width=data.interface['features']
        np.testing.assert_array_equal(data.observations[0,:width],data.observations[0,width:])
        np.testing.assert_array_equal(data.next_observations[0,:width],data.observations[0,width:])
        np.testing.assert_array_equal(data.observations[1],data.next_observations[0])

    def test_rejected_interval_clears_history(self):
        path=self.export()
        self.rewrite(path,lambda a:a['bc_mask'].__setitem__(1,False))
        data=load_exports([path],history=3);width=data.interface['features']
        self.assertEqual(len(data.actions),3)
        np.testing.assert_array_equal(data.observations[1,:width],data.observations[1,2*width:])

    def test_rejects_duplicate_reward_views(self):
        path=self.export()
        with self.assertRaisesRegex(ValueError,'Repeated recording'):
            load_exports([path,path])

    def test_rejects_corrupt_transitions(self):
        path=self.export()
        with (path/'transitions.npz').open('ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):load_exports([path])

    def test_diagnostic_requires_explicit_opt_in(self):
        path=self.export();m=json.loads((path/'manifest.json').read_text())
        m['session']['settings']['diagnostic_virtual_pad']=True
        (path/'manifest.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'Diagnostic fixture'):load_exports([path])
        self.assertGreater(len(load_exports([path],allow_diagnostic=True).actions),0)

    def test_discrete_iql_and_continuous_cql_rejected(self):
        with self.assertRaisesRegex(ValueError,'continuous'):load_exports([self.export()],algorithm='iql')
        path=self.export('modern',mode='modern')
        with self.assertRaisesRegex(ValueError,'discrete'):load_exports([path],algorithm='cql')
        data=load_exports([path],algorithm='iql')
        self.assertIsNone(data.interface['action_count'])
        self.assertTrue(np.isin(data.actions[:,2:],[-1,1]).all())

    def test_pixels_require_verified_extraction(self):
        with self.assertRaises((ValueError,FileNotFoundError)):load_exports([self.export()],mode='visual')

    def test_no_eligible_data_rejected(self):
        path=self.export()
        self.rewrite(path,lambda a:a['bc_mask'].__setitem__(slice(None),False))
        with self.assertRaisesRegex(ValueError,'No quality-eligible'):load_exports([path])

    def test_runtime_interface_rejects_different_action_codec(self):
        data=load_exports([self.export()]);actual=copy.deepcopy(data.interface)
        actual['action_count']=4608
        with self.assertRaisesRegex(ValueError,'action_count'):validate_interface(data.interface,actual)

    def test_paused_reset_rejected_when_pause_is_excluded(self):
        for menus,pause,allowed in ((False,False,False),(True,True,False),(True,False,True)):
            with self.subTest(menus=menus,pause=pause):
                base=SyntheticEnv(raw_menu_buttons=menus,exclude_raw_pause=pause)
                base.reset=lambda **kwargs:(base.observation(),dict(diagnostics=dict(ui=dict(valid=True,kind=4))))
                env=CleanRLObservationEnv(CleanRLActionEnv(base),base.description,history=1)
                try:
                    if allowed:env.reset()
                    else:
                        with self.assertRaisesRegex(RuntimeError,'gameplay-ready'):env.reset()
                finally:env.close()

    def test_offline_rl_evaluation_requires_matching_reward_objective(self):
        saved=dict(reward=dict(mode='game_score',score_scale=.001))
        validate_reward(saved,dict(env=dict(reward_mode='game_score',score_scale=.001)),'cql')
        for env in (dict(reward_mode='outcome'),dict(reward_mode='game_score',score_scale=1.)):
            with self.assertRaisesRegex(ValueError,'mismatch'):validate_reward(saved,dict(env=env),'cql')
        validate_reward(saved,dict(env=dict(reward_mode='outcome')),'bc')

    @unittest.skipUnless(importlib.util.find_spec('d3rlpy'),'optional d3rlpy not installed')
    def test_explicit_next_state_and_terminal_survive_library_adapter(self):
        data=load_exports([self.export()],algorithm='cql',history=1)
        replay=replay_buffer(data)
        self.assertEqual(replay.transition_count,len(data.actions))
        for i,episode in enumerate(replay.episodes):
            transition=replay.transition_picker(episode,0)
            np.testing.assert_array_equal(transition.next_observation,data.next_observations[i])
            self.assertEqual(transition.terminal,float(data.terminals[i]))
        self.assertEqual(replay.dataset_info.action_size,2304)


if __name__=='__main__':unittest.main()
