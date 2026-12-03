import json
from pathlib import Path
import struct
import unittest
from unittest.mock import Mock, patch

from src.environment.pcsx2_backend import Field, PineClient, Pcsx2Backend, matches


class PineTests(unittest.TestCase):
    def setUp(self):
        self.client = PineClient.__new__(PineClient)
        self.client._request = Mock()

    def test_typed_read_only_batch(self):
        self.client._request.return_value = struct.pack("<IBhf", 0, 7, -23, 2.5)
        fields = [Field("byte", 1, "u8"), Field("hp", 2, "i16"), Field("pos", 4, "f32")]
        self.assertEqual(self.client.read(fields), {"byte": 7, "hp": -23, "pos": 2.5})
        payload = self.client._request.call_args.args[0]
        self.assertEqual([payload[0], payload[1], payload[6], payload[11]], [15, 0, 1, 2])

    def test_slot_ten(self):
        self.client._request.return_value = b""
        self.client.load_slot(10)
        self.client._request.assert_called_once_with(bytes([10, 10]))
        for value in [0, 11, True, -1]:
            with self.assertRaises(ValueError):
                self.client.load_slot(value)

    def test_bad_address(self):
        with self.assertRaises(ValueError):
            self.client.read([Field("x", 0x2000000, "u8")])
        self.client._request.assert_not_called()

    def test_pause_and_malformed_response(self):
        self.client._request.return_value = struct.pack("<I", 1)
        with self.assertRaisesRegex(RuntimeError, "running"):
            self.client.read([])
        self.client._request.return_value = b""
        with self.assertRaisesRegex(RuntimeError, "Malformed"):
            self.client.read([])

    def test_partial_socket_reads(self):
        client = PineClient.__new__(PineClient)
        client.socket = Mock()
        client.socket.recv.side_effect = [b"a", b"bc"]
        self.assertEqual(client._receive(3), b"abc")
        client.socket.recv.side_effect = [b""]
        with self.assertRaises(ConnectionError):
            client._receive(1)

    def test_packet_header_and_error(self):
        client = PineClient.__new__(PineClient)
        client.socket = Mock()
        client._receive = Mock(side_effect=[struct.pack("<I", 6), b"\0x"])
        self.assertEqual(client._request(b"abc"), b"x")
        client.socket.sendall.assert_called_once_with(struct.pack("<I", 7) + b"abc")
        client._receive = Mock(side_effect=[struct.pack("<I", 5), b"\xff"])
        with self.assertRaises(RuntimeError):
            client._request(b"a")


class BackendTests(unittest.TestCase):
    def setUp(self):
        with open("data/env_config.example.json", encoding="utf-8") as stream:
            self.config = json.load(stream)
        self.config["reset"].update(state_file=str(Path(__file__).resolve()),
                                    expected={"health": {"value": 100}}, settle_seconds=0)
        self.config["results_ready"] = {"address": "0x100", "type": "u8", "equals": 1}
        self.client, self.pad = Mock(), Mock()
        self.client.game_id.return_value = "SLUS-20984"

    def make(self):
        return Pcsx2Backend(self.config, client=self.client, controller=self.pad)

    def values(self, backend):
        values = {field.name: 0 for field in backend.fields}
        values["health"] = 100
        return values

    def test_raw_layout_candidate_not_terminal(self):
        backend = self.make()
        values = self.values(backend)
        values["failure_candidate_raw"] = 1
        snapshot = backend._snapshot(values)
        self.assertFalse(snapshot.failure)
        self.assertEqual(snapshot.observation["enemies"].shape, (4, 4))
        self.assertEqual(snapshot.observation["items"].shape, (0, 6))
        addresses = {field.name: field.address for field in backend.fields}
        self.assertEqual(addresses["enemy_3_health"], 0x477D00 + 0x580)
        self.assertEqual(addresses['enemy_0_action_category'],0x4753F0+0x48)
        self.assertEqual(snapshot.observation['enemy_mask'].shape,(4,))

    def test_zero_reward_can_omit_results_ready(self):
        self.config['env']['reward_mode']='zero';self.config['results_ready']=None
        backend=self.make();snapshot=backend._snapshot(self.values(backend))
        self.assertFalse(snapshot.score_ready)

    def test_body_removal_masks_slot_without_reward_or_permanent_deletion(self):
        backend=self.make();values=self.values(backend)
        for i in range(4):
            values.update({f'enemy_{i}_a':10+i,f'enemy_{i}_b':20+i,
                           f'enemy_{i}_health':100,f'enemy_{i}_allocated':1,
                           f'enemy_{i}_allocated_start':1,f'enemy_{i}_type':1,f'enemy_{i}_type_start':1})
        for action in (7,8,9,10,11):
            values.update(enemy_1_action_category=4,enemy_1_action_category_start=4,
                          enemy_1_action_id=action,enemy_1_action_id_start=action)
            snap=backend._snapshot(values)
            self.assertEqual(snap.observation['enemy_mask'].tolist(),[1,0,1,1])
            self.assertEqual(snap.observation['enemies'][1].tolist(),[0,0,0,0])
            self.assertEqual(snap.observation['enemies'][2].tolist(),[12,22,100,1])
            self.assertEqual(snap.diagnostics['body_removal_enemy_rows'],[1])
            self.assertFalse(snap.success)
            from src.environment.outbreak_env import OutbreakEnv
            self.assertIs(OutbreakEnv(backend)._validate(snap),snap)

        values.update(enemy_1_action_id=5,enemy_1_action_id_start=5)
        snap=backend._snapshot(values)
        self.assertEqual(snap.observation['enemy_mask'].tolist(),[1,1,1,1])
        self.assertEqual(snap.observation['enemies'][1].tolist(),[11,21,100,1])
        self.assertEqual(values['enemy_1_health'],100)

        values.update(enemy_1_type=0x20,enemy_1_type_start=0x20,
                      enemy_1_action_id=7,enemy_1_action_id_start=7)
        self.assertEqual(backend._snapshot(values).observation['enemy_mask'][1],1)
        values['enemy_1_action_id_start']=5
        self.assertEqual(backend._snapshot(values).observation['enemy_mask'][1],0)
        values['enemy_1_action_id_start']=7
        values['enemy_1_allocated']=values['enemy_1_allocated_start']=0
        self.assertEqual(backend._snapshot(values).observation['enemy_mask'][1],0)

    def test_explicit_failure(self):
        self.config["failure_condition"] = {"address": "0x101", "type": "u8", "equals": 2}
        backend = self.make()
        values = self.values(backend)
        values["failure_raw"] = 2
        self.assertTrue(backend._snapshot(values).failure)

    def test_reset_checks_anchors(self):
        backend = self.make()
        stale = self.values(backend)
        stale["health"] = 50
        self.client.read.side_effect = [stale, self.values(backend)]
        self.assertEqual(backend.reset().observation["player"][3], 100)
        self.client.load_slot.assert_called_once_with(10)
        self.assertEqual(self.client.read.call_count, 2)

    def test_reset_mismatch(self):
        backend = self.make()
        stale = self.values(backend)
        stale["health"] = 50
        self.client.read.return_value = stale
        with patch("src.environment.pcsx2_backend.time.monotonic", side_effect=[0, 11]):
            with self.assertRaisesRegex(RuntimeError, "anchors"):
                backend.reset()

    def test_missing_gate_blocks_before_connection(self):
        self.config["results_ready"] = None
        with self.assertRaisesRegex(ValueError, "results_ready"):
            self.make()
        self.client.game_id.assert_not_called()

    def test_wrong_game_closes(self):
        self.client.game_id.return_value = "OTHER"
        with self.assertRaisesRegex(RuntimeError, "SLUS"):
            self.make()
        self.client.close.assert_called_once()

    def test_invalid_timing(self):
        self.config["reset"]["timeout_seconds"] = 0
        with self.assertRaises(ValueError):
            self.make()

    def test_mask(self):
        self.assertTrue(matches(9, {"mask": "0x08", "equals": 8}))
        self.assertFalse(matches(1, {"mask": "0x08", "equals": 8}))


if __name__ == "__main__":
    unittest.main()
