import copy
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from tools.training_resources import memory_profile,collection_arguments,collection_migration,valid_collection_migration,disable_private_rendering,disable_private_texture_preloading


class TrainingResourceTests(unittest.TestCase):
    def test_null_renderer_is_private_and_rejects_non_pose_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'inis').mkdir()
            settings=root/'inis/PCSX2.ini';settings.write_text('[EmuCore/GS]\nRenderer = -1\n')
            config=root/'environment.json';config.write_text(json.dumps(dict(pose_only=True,parallel_worker=dict(index=0))))
            manifest=dict(environment_config=str(config),application_data_path=str(root))
            with patch('tools.train_session.validate_instance_config') as validate:
                result=disable_private_rendering(manifest);validate.assert_called_once()
                self.assertEqual(result['renderer_id'],11)
                self.assertIn('Renderer = 11',settings.read_text())
                preload=disable_private_texture_preloading(manifest)
                self.assertTrue(preload['renderer_unchanged']);self.assertEqual(preload['texture_preloading'],0)
                self.assertIn('texture_preloading = 0',settings.read_text());self.assertIn('Renderer = 11',settings.read_text())
                config.write_text(json.dumps(dict(pose_only=False,parallel_worker=dict(index=0))))
                with self.assertRaisesRegex(ValueError,'pose-only'):disable_private_rendering(manifest)
                with self.assertRaisesRegex(ValueError,'pose-only'):disable_private_texture_preloading(manifest)
                config.write_text(json.dumps(dict(pose_only=True)))
                with self.assertRaisesRegex(ValueError,'private'):disable_private_rendering(manifest)

    def test_single_worker_preserves_batch_and_minibatch_sizes(self):
        saved=dict(num_steps=128,num_envs=4,num_minibatches=4,learning_rate=5e-5,update_epochs=4)
        before=copy.deepcopy(saved);current=collection_arguments(saved,1,True)
        self.assertEqual(current['num_steps']*current['num_envs'],512)
        self.assertEqual(current['num_steps']*current['num_envs']//current['num_minibatches'],128)
        self.assertEqual(collection_arguments(current,1,True),current)
        self.assertEqual(saved,before);self.assertEqual(current['learning_rate'],saved['learning_rate'])
        self.assertEqual(current['update_epochs'],saved['update_epochs'])

    def test_lower_reserve_cannot_be_used_with_multiple_emulators(self):
        for workers in (2,4):
            with self.assertRaisesRegex(ValueError,'exactly one'):memory_profile(workers,True)
        default=memory_profile(4);small=memory_profile(1,True)
        self.assertEqual(default['physical_reserve_gib'],4.)
        self.assertGreaterEqual(small['physical_reserve_gib'],1.5)
        self.assertGreaterEqual(small['prelaunch_reserve_gib']-small['physical_reserve_gib'],1.25)
        self.assertTrue(small['commit_and_storage_guards_unchanged'])

    def test_migration_cannot_allow_an_accidental_batch_change(self):
        old=dict(num_steps=128,num_envs=4,num_minibatches=4)
        new=collection_arguments(old,1,True);record=collection_migration(old,new)
        self.assertTrue(valid_collection_migration(record,old,new))
        self.assertFalse(valid_collection_migration(None,old,new))
        self.assertFalse(valid_collection_migration(record,old,dict(new,num_steps=256)))
        self.assertFalse(valid_collection_migration(record,old,dict(new,num_minibatches=2)))
        self.assertFalse(valid_collection_migration(record,old,dict(new,num_envs=2)))


if __name__=='__main__':unittest.main()
