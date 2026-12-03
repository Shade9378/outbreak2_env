import unittest
import json
from pathlib import Path
import tempfile

from tools.live_action_validation import TraceClient
from tools.summarize_action_validation import summarize


class TraceClientTests(unittest.TestCase):
    def test_only_owned_target_and_guarded_traversal_are_recorded(self):
        values = dict(tick=100., player_allocated=1, action_category=1,
            action_id=42, action_phase=1, door_interaction_variant=31, door_traversal_mode=1)
        for name in ('player_allocated', 'action_category', 'action_id', 'action_phase',
                     'door_interaction_variant', 'door_traversal_mode'):
            values[name+'_start'] = values[name]
        class Source:
            def read(self, fields):
                return dict(values)
        emitted = []
        indexes = []
        client = TraceClient(Source(), lambda row, **kwargs: emitted.append(row))
        client.input_index = 2
        client.input_reader = lambda index: indexes.append(index) or dict(buttons=0)
        client.read([])
        self.assertEqual(indexes, [2])
        self.assertTrue(client.last['door_detector']['active'])
        self.assertEqual(client.last['virtual_input'], dict(buttons=0))
        client.read([])
        self.assertEqual(len(emitted), 1)
        values['action_phase_start'] = 99
        client.read([])
        self.assertIsNone(client.last['door_detector']['active'])
        self.assertEqual(len(emitted), 2)

    def test_auxiliary_reads_cannot_replace_player_sample(self):
        class Source:
            def read(self, fields):
                return dict(door_hp=100)
        client = TraceClient(Source(), lambda *args, **kwargs: self.fail('unexpected sample'))
        self.assertEqual(client.read([]), dict(door_hp=100))
        self.assertIsNone(client.last)

    def test_entry_input_and_missing_loopback_are_not_neutral_proof(self):
        def state(tick, active, buttons):
            row = dict(tick=tick, resource_room=3, position_a=0, position_b=0,
                heading=0, door_detector=dict(active=active))
            if buttons is not None:
                row['virtual_input'] = dict(buttons=buttons)
            return row
        before = state(1, False, 0)
        rows = [dict(event='command_begin', monotonic_seconds=0,
            command=dict(tag='cross'), state=before)]
        rows.extend(dict(event='sample', monotonic_seconds=i, state=s) for i, s in enumerate([
            state(2, True, 1), state(3, True, 0), state(4, True, None),
            state(5, True, 1), state(6, False, 0)], 1))
        rows.append(dict(event='command_done', monotonic_seconds=5,
            after=state(6, False, 0), actions_seen=[], aim_range=[0, 0], outcomes=[]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trace.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
            window = summarize(path)['commands'][0]['windows'][0]
        self.assertEqual(window['nonneutral_at_entry_tick'], 1)
        self.assertEqual(window['nonneutral_after_entry_tick'], 1)
        self.assertEqual(window['xinput_missing'], 1)
        self.assertEqual(window['counter_units'], 4)
