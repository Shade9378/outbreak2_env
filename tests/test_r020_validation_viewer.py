"""Offline checks; never connects to an emulator or changes game files."""
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
import tkinter as tk
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import r020_validation_viewer as viewer


class GeometryTests(unittest.TestCase):
    def test_door_states_and_missing_information(self):
        from door_map_status import door_status
        self.assertEqual(door_status(None,1),'unknown')
        self.assertEqual(door_status(dict(door1_state_raw=0,door1_lock_raw=3),1),'locked')
        self.assertEqual(door_status(dict(door1_state_raw=0,door1_lock_raw=2),1),'unlocked')
        self.assertEqual(door_status(dict(door1_state_raw=2,door1_lock_raw=3),1),'open')
        self.assertEqual(door_status(dict(door1_state_raw=1,door1_lock_raw=2),1),'changing')
        self.assertEqual(door_status(dict(door1_state_raw=99,door1_lock_raw=2),1),'unknown')
        self.assertEqual(door_status(dict(door2_lock_raw=12),2),'locked')
        self.assertEqual(door_status(dict(door2_lock_raw=4,door1_state_raw=2),2),'unlocked')
        self.assertEqual(door_status(dict(door3_lock_raw_unverified=0),3),'unlocked')
        self.assertEqual(door_status(dict(door2_lock_raw=255),2),'unknown')
        self.assertEqual(door_status({},None),'unknown')

    def test_near_zoo_tables_preserve_unknown_kinds(self):
        import struct
        from add_near_zoo_transitions import parse_regions
        rows=[]
        for kind in (0,11):
            words=[kind,4,0,0,0,10,10,10,10,0,0,220,0,2]+[0]*30
            rows.append(struct.pack('<44i',*words))
        table=struct.pack('<4I',1,2,16,192)+b''.join(rows)
        parsed=parse_regions(table,100,{'0400200'})
        self.assertEqual(parsed[0]['candidate_target_room'],'0400200')
        self.assertNotIn('candidate_target_room',parsed[1])
        self.assertEqual(parsed[1]['role_status'],'UNKNOWN')
        with self.assertRaises(ValueError):parse_regions(table[:-4],100,{'0400200'})

    def test_connection_candidates_use_reciprocal_regions(self):
        from r020_map_connections import candidate_connections
        def room(target,index,x):
            return dict(transitions=[dict(candidate_target_room=target,index=index,
                polygon_xz=[[x,0],[x+2,0],[x+2,2],[x,2]],vertical_interval=[0,10],kind_raw=0)])
        links=candidate_connections(dict(rooms={'a':room('b',0,0),'b':room('a',2,10),'c':room('missing',0,20)}))
        self.assertEqual(len(links),2)
        self.assertEqual(links[0]['horizontal_gap'],10)
        self.assertTrue(links[0]['reciprocal_candidate'])
        self.assertFalse(links[0]['runtime_verified'])
        self.assertIsNone(links[1]['target_center_xz'])

    def test_coordinates_and_vertical_projection(self):
        sample = dict(position_a=123, position_b=456)
        self.assertEqual(viewer.mapped_position(sample), (123, 456))
        self.assertEqual(viewer.mapped_position(sample, True), (456, 123))
        self.assertIsNone(viewer.mapped_position(dict(position_a=float('nan'), position_b=0)))
        triangle = [[0, 0, 0], [10, 10, 0], [0, 0, 10]]
        self.assertAlmostEqual(viewer.floor_height(triangle, 2, 2), 2)
        self.assertIsNone(viewer.floor_height(triangle, 20, 20))
        self.assertIsNone(viewer.floor_height([[0, 0, 0], [0, 10, 0], [0, 0, 10]], 0, 2))
        polygon = [[0, 0], [10, 0], [10, 10], [0, 10]]
        self.assertTrue(viewer.inside_polygon(polygon, 5, 5))
        self.assertTrue(viewer.inside_polygon(polygon, 0, 5))
        self.assertFalse(viewer.inside_polygon(polygon, 11, 5))

    def test_worker_read_contract_and_wrong_game(self):
        stop = threading.Event()
        messages = queue.Queue(maxsize=30)
        class FakePine:
            def __init__(self, port): self.sock = self
            def settimeout(self, seconds): pass
            def close(self): pass
            def string(self, opcode): return 'fake version' if opcode == 8 else 'SLUS_209.84'
            def status(self): return 0
            def snapshot(self, fields):
                self.fields = fields
                stop.set()
                return dict(position_a=10, position_b=20, emulator_status_raw=0)
        with patch.object(viewer, 'ReadOnlyPine', FakePine):
            viewer.pine_worker(28011, 5, stop, messages)
        rows = list(messages.queue)
        self.assertEqual([k for k, _ in rows], ['connected', 'sample', 'ended'])
        self.assertIn('sample_utc', rows[1][1])
        self.assertTrue(all(op in (0, 1, 2) for _, op, _, _ in viewer.RUNTIME_FIELDS))
        class WrongGame(FakePine):
            def string(self, opcode): return 'fake' if opcode == 8 else 'OTHER'
            def snapshot(self, fields): raise AssertionError('Must not read another game')
        messages = queue.Queue()
        with patch.object(viewer, 'ReadOnlyPine', WrongGame):
            viewer.pine_worker(28011, 5, threading.Event(), messages)
        self.assertEqual(messages.get()[0], 'error')

    def test_mutation_commands_refused_before_transmission(self):
        from log_r020_transition import ReadOnlyPine
        pine = ReadOnlyPine.__new__(ReadOnlyPine)
        for opcode in (4, 5, 6, 7, 9, 10):
            with self.assertRaises(ValueError): pine.request([(opcode, 0)])


class OfflineViewerTests(unittest.TestCase):
    def test_live_colors_bind_pairs_and_reset_on_disconnect(self):
        from door_map_status import COLORS,door_key
        path=viewer.ROOT/'derived/near_zoo_candidate_scenario.json'
        data=json.loads(path.read_text())
        root=tk.Tk();root.withdraw();app=viewer.Viewer(root,data,path)
        try:
            app.overview.set(True);app.view_changed()
            with tempfile.TemporaryDirectory(dir=viewer.ROOT/'tests',prefix='viewer_test_') as temp:
                app.binding_path=Path(temp)/'bindings.json'
                key=door_key('0400100',0,app.connections)
                self.assertEqual(key,door_key('0400200',0,app.connections))
                app.selected_door.set(key);app.selected_slot.set('Runtime door 1');app.bind_door()
                saved=json.loads(app.binding_path.read_text())
                self.assertFalse(saved['runtime_verified'])
                self.assertEqual(saved['bindings'][key],1)
                for state,raw,lock in [('locked',0,3),('unlocked',0,2),('open',2,2)]:
                    app.messages.put(('sample',dict(position_a=13330.,position_b=14700.,door1_state_raw=raw,door1_lock_raw=lock)))
                    app.poll()
                    for rid in ('0400100','0400200'):
                        ids=app.canvas.find_withtag(f'transition_{rid}_0')
                        polygon=next(i for i in ids if app.canvas.type(i)=='polygon')
                        self.assertEqual(app.canvas.itemcget(polygon,'outline'),COLORS[state])
                    other=app.canvas.find_withtag('transition_0400100_1')
                    self.assertEqual(app.canvas.itemcget(other[0],'outline'),COLORS['unknown'])
                app.disconnect()
                polygon=app.canvas.find_withtag('transition_0400100_0')[0]
                self.assertEqual(app.canvas.itemcget(polygon,'outline'),COLORS['unknown'])
                app.selected_slot.set('Unbound');app.bind_door()
                self.assertNotIn(key,app.bindings)
        finally:app.close()

    def test_near_zoo_candidate_supports_observed_runtime_position(self):
        path=viewer.ROOT/'derived/near_zoo_candidate_scenario.json'
        if not path.exists():self.skipTest('Optional candidate artifact not generated')
        data=json.loads(path.read_text())
        root=tk.Tk();root.withdraw()
        app=viewer.Viewer(root,data,path)
        try:
            app.overview.set(True);app.view_changed()
            self.assertEqual([len(r['transitions']) for r in data['rooms'].values()],[2,2,3])
            self.assertEqual(len(app.connections),4)
            self.assertEqual(len(app.canvas.find_withtag('connection')),3)
            self.assertTrue(any('0400400' in app.canvas.itemcget(item,'text') for item in app.canvas.find_withtag('graph') if app.canvas.type(item)=='text'))
            outside=next(link for link in app.connections if link['target_room']=='0400400')
            self.assertIsNone(outside['target_center_xz'])
            self.assertFalse(outside['runtime_verified'])
            app.sample=dict(position_a=13449.8203125,position_b=14671.5888671875)
            app.update_match()
            self.assertNotIn('Outside ALL',app.match.get())
            self.assertIn('0400100',app.match.get())
            self.assertEqual(app.group,'040')
            for rid in data['rooms']:
                app.room.set(rid);app.draw()
                self.assertGreater(len(app.canvas.find_all()),10)
        finally:app.close()

    def test_six_room_rendering_overlay_and_recording(self):
        path = viewer.ROOT / 'derived/r020_scenario.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        root = tk.Tk()
        root.withdraw()
        app = viewer.Viewer(root, data, path)
        try:
            for room_id in data['rooms']:
                app.room.set(room_id)
                app.context_changed(room_changed=True)
                for flag in app.show.values(): flag.set(True)
                app.draw()
                self.assertGreater(len(app.canvas.find_all()), 10)
                p = app.center[:]
                recovered = app.world(*app.screen(*p))
                self.assertEqual(tuple(p), recovered)
            app.room.set('0200100')
            app.context_changed(room_changed=True)
            app.overview.set(True)
            app.view_changed()
            self.assertEqual(len(app.connections),5)
            self.assertEqual(len(app.canvas.find_withtag('connection')),5)
            self.assertGreater(len(app.canvas.find_withtag('graph')),6)
            self.assertEqual(app.context()['map_view'],'combined')
            self.assertEqual(app.center,[9250.0,12850.0])
            app.overview.set(False)
            app.view_changed()
            item = app.current_room()['items'][0]
            sample = dict(position_a=item['position'][0], position_b=item['position'][2], emulator_status_raw=0)
            app.messages.put(('sample', sample))
            app.poll()
            self.assertEqual(len(app.trail), 1)
            self.assertEqual(len(app.canvas.find_withtag('live')), 2)
            self.assertIn('Ground heights under point', app.match.get())
            app.label.set('Observed room')
            app.axes.set(viewer.AXES[1])
            app.context_changed()
            self.assertEqual(app.label.get(), 'Observed room')
            self.assertEqual(len(app.trail), 0)
            with tempfile.TemporaryDirectory(dir=viewer.ROOT / 'tests', prefix='viewer_test_') as temp:
                app.session = viewer.Session(Path(temp), app.context())
                output = app.session.path
                app.note.set('T0 crossed manually')
                app.mark('Crossed')
                app.stop_recording()
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                self.assertEqual([r['kind'] for r in rows], ['metadata', 'observation', 'recording_stopped'])
                self.assertEqual(rows[1]['note'], 'T0 crossed manually')
                self.assertEqual(rows[1]['manual_room_name'], 'Observed room')
            self.assertEqual(rows[1]['runtime'], sample)


            app.axes.set(viewer.AXES[0])
            app.sample=dict(position_a=13449.8203125,position_b=14671.5888671875)
            app.draw_live();app.update_match()
            self.assertIn('OFF SCREEN',app.player_visibility.get())
            self.assertIn('Outside ALL r020 room bounds',app.match.get())
            app.canvas.config(width=1000,height=550)


            with patch.object(app.canvas,'winfo_width',return_value=1000),patch.object(app.canvas,'winfo_height',return_value=550):
                app.fit(include_player=True)
                self.assertIn('Player visible',app.player_visibility.get())
                x,y=app.screen(13449.8203125,14671.5888671875)
                self.assertTrue(12<=x<=988 and 12<=y<=538)
                app.center_player()
                self.assertEqual(app.screen(13449.8203125,14671.5888671875),(500,275))
            app.disconnect()
            app.messages.put(('error', 'deliberate disconnect timeout'))
            app.messages.put(('sample', sample))
            app.poll()
            self.assertIsNone(app.sample)
            self.assertTrue(app.connection.get().startswith('Disconnected'))
            self.assertEqual(len(app.canvas.find_withtag('live')), 0)
        finally:
            app.close()


if __name__ == '__main__': unittest.main()
