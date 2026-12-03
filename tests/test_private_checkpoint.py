import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from tools import private_checkpoint as checkpoint


class PrivateCheckpointTests(unittest.TestCase):
    def config(self, root):
        application = root/'derived/training/private/PCSX2'
        return dict(port=28111, reset=dict(slot=8, state_file=str(application/'sstates/GAME.08.p2s')),
                    input_guard=dict(settings_file=str(application/'inis/PCSX2.ini')))

    def test_rejects_source_paths_reset_slot_and_main_port(self):
        root = Path(checkpoint.__file__).resolve().parents[1]
        config = self.config(root)
        self.assertEqual(checkpoint.checkpoint_path(config, 9).name, 'GAME.09.p2s')
        with self.assertRaises(ValueError):
            checkpoint.checkpoint_path(config, 8)
        for field, value in [('port', 28011), ('reset', dict(slot=8, state_file=str(root/'original/GAME.08.p2s'))),
                             ('input_guard', dict(settings_file=str(root/'original/inis/PCSX2.ini')))]:
            changed = copy.deepcopy(config)
            changed[field] = value
            with self.assertRaises(ValueError):
                checkpoint.checkpoint_path(changed, 9)

    def test_private_save_backs_up_old_copy_and_preserves_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self.config(root)
            state = Path(config['reset']['state_file'])
            state.parent.mkdir(parents=True)
            state.write_bytes(b'reset fixture')
            target = state.with_name('GAME.09.p2s')
            target.write_bytes(b'previous private slot')
            client = Mock()
            client.socket.getpeername.return_value = ('127.0.0.1', 28111)
            def request(payload):
                self.assertEqual(payload, bytes([9, 9]))
                with zipfile.ZipFile(target, 'w') as archive:
                    archive.writestr('metadata', 'new checkpoint')
                return b''
            client._request.side_effect = request
            with patch.object(checkpoint, '__file__', str(root/'tools/private_checkpoint.py')):
                result = checkpoint.save_checkpoint(client, config, 9, root/'derived/evidence')
            self.assertEqual(Path(result['replaced_private_copy_backup']).read_bytes(), b'previous private slot')
            self.assertEqual(state.read_bytes(), b'reset fixture')
            self.assertEqual(hashlib.sha256(Path(result['evidence']).read_bytes()).hexdigest(), result['sha256'])

    def test_connection_mismatch_prevents_any_save_request(self):
        root = Path(checkpoint.__file__).resolve().parents[1]
        client = Mock()
        client.socket.getpeername.return_value = ('127.0.0.1', 28011)
        with self.assertRaises(ValueError):
            checkpoint.save_checkpoint(client, self.config(root), 9, root/'derived/evidence')
        client._request.assert_not_called()

    def test_redirected_slot_is_rejected(self):
        root = Path(checkpoint.__file__).resolve().parents[1]
        original = Path.resolve
        def resolve(path, *args, **kwargs):
            if path.name == 'GAME.09.p2s':
                return root/'original/GAME.09.p2s'
            return original(path, *args, **kwargs)
        with patch.object(Path, 'resolve', resolve):
            with self.assertRaises(ValueError):
                checkpoint.checkpoint_path(self.config(root), 9)
