"""Synthetic end-to-end dataset/training tests; no emulator or game inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.environment.actions import from_input,validate
from src.environment.observations import ObservationEncoder,PLAYER_FIELDS,flatten
from src.data_pipeline.demonstrations import export_session,split_sessions
from src.environment.outbreak_env import OutbreakEnv,Snapshot
from src.environment.telemetry_backend import TelemetryBackend,telemetry_fields
from tests.test_outbreak_env import FakeBackend


def scenario():
    def room(offset):return {'geometry':{'ground_candidate':{'triangles':[{'vertices':[[offset,0,0],[offset+100,0,0],[offset,0,100]]}]},'wall_candidate':{'triangles':[]}},'doors':[]}
    return {'rooms':{'0400100':room(0),'0400200':room(1000)}}


def sample(tick=0):
    s={k:0 for k in PLAYER_FIELDS}
    s.update(player_allocated=1,position_a=10.,position_height=0.,position_b=20.,health=1000,
             character=5,tick=tick,resource_scenario=40,resource_room=1,resource_variant=0)
    for k in ('player_allocated','action_category','action_id','action_phase','door_interaction_variant',
              'door_traversal_mode','resource_scenario','resource_room','resource_variant'):s[k+'_start']=s[k]
    return s


def binding(mode='tank'):
    channels={n:{'path':['buttons',i]} for i,n in enumerate(('up','down','left','right','cross','square','circle','triangle','l1','r1','l2','r2'))}
    channels.update(stick_x={'path':['axes',0]},stick_y={'path':['axes',1]})
    return dict(verified=True,mode=mode,channels=channels)


def recording(root,name,identity=1,mixed=False):
    folder=root/name;folder.mkdir()
    (folder/'session.json').write_text(json.dumps(dict(status='complete',settings={'player':1},identity=identity)))
    with (folder/'states.jsonl').open('w') as f:
        for i in range(5):
            t=i*200_000_000+10_000_000
            f.write(json.dumps(dict(read_start_ns=t-1_000_000,read_end_ns=t,decoded={'sample':sample(i*12)}))+'\n')
    with (folder/'inputs.jsonl').open('w') as f:
        for i in range(82):
            buttons=[0]*12;buttons[4]=int(mixed and i%2==0)
            f.write(json.dumps(dict(poll_start_ns=i*10_000_000,poll_end_ns=i*10_000_000+100,buttons=buttons,axes=[0.,0.],identity=identity))+'\n')
    with (folder/'frames.jsonl').open('w') as f:
        for i in range(25):
            f.write(json.dumps(dict(capture_end_ns=i*33_000_000,frame=i,repeated=False,pcsx2_foreground=True))+'\n')
    return folder


class PipelineTests(unittest.TestCase):
    def test_result_profile_reads_fresh_score_after_guarded_result_pointer(self):
        from unittest.mock import Mock
        from tests.test_episode_signals import result
        from src.environment.episode_signals import PROFILE
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'map.json';path.write_text(json.dumps(scenario()))
            config=dict(action_mode='tank',enemy_bases=[],item_count=0,scenario_file=str(path),
                env={'reward_mode':'game_score'},episode_profile=dict(name=PROFILE,success_verified=True,
                    failure_verified=True,results_verified=True),
                reset=dict(slot=3,state_file=str(path),expected={'health':{'value':1000}}))
            client,pad=Mock(),Mock();client.game_id.return_value='SLUS-20984'
            backend=TelemetryBackend(config,client=client,controller=pad)
            values={f.name:0 for f in backend.fields};values.update(sample());values.update(result())
            fresh={k:v for k,v in values.items() if k.endswith('_guard') or k=='episode_result_state'}
            fresh['episode_result_score']=37
            client.read.side_effect=[values,fresh]
            snapshot=backend.read()
            self.assertEqual(snapshot.score,37);self.assertTrue(snapshot.score_ready);self.assertTrue(snapshot.failure)
            self.assertEqual(client.read.call_count,2)
            backend.close()

    def test_held_record_zero_entry_and_torn_inventory(self):
        s=sample();s.update(inventory_0=126,inventory_0_end=126,equipped=126)
        for key,value in dict(allocated=1,entry=0,appearance=30,behavior=38).items():
            s['item_126_'+key]=value;s['item_126_'+key+'_start']=value
        s['item_126_uses']=8
        encoder=ObservationEncoder(scenario(),resolution=8)
        observation=encoder.encode(s)
        self.assertEqual(observation['inventory_mask'][0],1)
        self.assertAlmostEqual(observation['inventory'][0,2],8/65535)
        s['inventory_0_end']=127
        self.assertEqual(encoder.encode(s)['inventory_mask'][0],0)
        s['inventory_0_end']=126;s['item_126_entry']=s['item_126_entry_start']=125
        self.assertEqual(encoder.encode(s)['inventory_mask'][0],0)

    def test_overlapping_rooms_do_not_leak_static_items(self):
        from tools.item_labels import world_item_visible
        encoder=ObservationEncoder(json.loads(Path('derived/wild_things_scenario.json').read_text()))
        rooms=encoder.scenario['rooms']
        self.assertTrue(encoder.inside(rooms['0400300'],13737,14809))
        self.assertFalse(world_item_visible('0400300',rooms,14000,13737,14809,encoder.inside))
        self.assertTrue(world_item_visible('0400100',rooms,14000,13737,14809,encoder.inside))
        self.assertTrue(world_item_visible('0400300',rooms,250,11698,11323,encoder.inside))
        ambiguous={'0400100':scenario()['rooms']['0400100'],'0400200':scenario()['rooms']['0400100']}
        self.assertFalse(world_item_visible('0400100',ambiguous,65534,10,20,encoder.inside))

    def test_only_current_room_and_unknown_masks(self):
        encoder=ObservationEncoder(scenario(),resolution=8)
        a=encoder.encode(sample());changed=scenario();changed['rooms']['0400200']['geometry']={}
        b=ObservationEncoder(changed,resolution=8).encode(sample())
        self.assertTrue(np.array_equal(a['map'],b['map']))
        self.assertEqual(a['enemy_mask'].sum(),0);self.assertEqual(a['inventory_mask'].sum(),0)
        self.assertTrue(np.isfinite(flatten(a)).all())
        self.assertNotIn('score',a);self.assertNotIn('completion',a)
        s=sample();s['action_phase_start']=99
        self.assertEqual(encoder.encode(s)['player_valid'].sum(),0)

    def test_action_mapping_and_modes_not_converted(self):
        b=binding();row={'buttons':[0]*12,'axes':[.5,-.75]}
        row['buttons'][1]=1;row['buttons'][6]=1
        self.assertEqual(from_input(row,b).tolist(),[2,0,0,1,0,0,0,0,0])
        modern=from_input(row,binding('modern'))
        np.testing.assert_allclose(modern[:2],[.5,-.75])
        b['verified']=False
        with self.assertRaises(ValueError):from_input(row,b)
        with self.assertRaises(ValueError):validate([1.5]+[0]*8,'tank')
        b=binding();row['buttons']=[0]*12;row['buttons'][0]=row['buttons'][2]=1
        self.assertEqual(from_input(row,b)[0],5)
        row['buttons'][1]=1
        with self.assertRaises(ValueError):from_input(row,b)

    def test_export_preserves_segments_and_gates_rl(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=recording(root,'raw',mixed=True)
            result=export_session(source,root/'dataset',binding(),scenario())
            self.assertEqual(result['report']['bc_eligible'],0)
            self.assertEqual(result['report']['rl_eligible'],0)
            segments=[json.loads(x) for x in (root/'dataset/segments.jsonl').read_text().splitlines()]
            self.assertGreater(len(segments[0]['segments']),2)
            with np.load(root/'dataset/transitions.npz') as data:
                self.assertFalse(data['terminated'].any());self.assertTrue(data['truncated'][-1])

    def test_verified_outcome_and_session_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=recording(root,'raw')
            ann=dict(verified=True,outcome='success',end_ns=810_000_000)
            result=export_session(source,root/'dataset',binding(),scenario(),ann)
            self.assertEqual(result['report']['rl_eligible'],4)
            with np.load(root/'dataset/transitions.npz') as data:
                self.assertEqual(data['rewards'].sum(),1);self.assertTrue(data['terminated'][-1])
            export_session(source,root/'duplicate',binding(),scenario(),ann)
            with self.assertRaises(ValueError):split_sessions([root/'dataset',root/'duplicate'])

    def test_verified_failure_game_score_export_matches_online_scale(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=recording(root,'raw')
            ann=dict(verified=True,outcome='failure',end_ns=810_000_000,
                     score_verified=True,result_score=8,score_recorded_ns=900_000_000)
            result=export_session(source,root/'score',binding(),scenario(),ann,reward_mode='game_score')
            self.assertEqual(result['dataset_schema'],'outbreak.demonstrations.v2')
            self.assertEqual(result['report']['outcome'],'failure')
            self.assertEqual(result['reward'],dict(mode='game_score',score_scale=.001))
            with np.load(root/'score/transitions.npz') as data:
                self.assertAlmostEqual(float(data['rewards'].sum()),.008)
                self.assertEqual(int(data['terminated'].sum()),1)
                self.assertTrue(data['rl_mask'][-1])

    def test_game_score_export_rejects_missing_unverified_or_stale_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=recording(root,'raw')
            valid=dict(verified=True,outcome='failure',end_ns=810_000_000,
                       score_verified=True,result_score=8,score_recorded_ns=900_000_000)
            for change in ({'verified':False},{'score_verified':False},{'result_score':True},
                           {'result_score':-1},{'result_score':2**32},{'result_score':float('nan')},
                           {'score_recorded_ns':800_000_000},{'score_recorded_ns':None}):
                with self.subTest(change=change),self.assertRaises(ValueError):
                    export_session(source,root/'invalid',binding(),scenario(),dict(valid,**change),reward_mode='game_score')
                self.assertFalse((root/'invalid').exists())
            with self.assertRaises(ValueError):
                export_session(source,root/'invalid',binding(),scenario(),valid,reward_mode='game_score',score_scale=0)

    def test_door_transition_hides_intermediate_observations(self):
        backend=FakeBackend();env=OutbreakEnv(backend,poll_interval=0,reward_mode='zero')
        env.reset()
        backend.tick=1;blocked=backend.snapshot(diagnostics={'control_blocked':True})
        backend.tick=8;unblocked=backend.snapshot(diagnostics={'control_blocked':False})
        backend.tick=2;uncertain=backend.snapshot(diagnostics={'control_blocked':None})
        backend.sequence=[blocked,uncertain,unblocked]
        _,_,_,_,info=env.step(np.zeros(9,dtype=int))
        self.assertEqual(info['traversal_wait_updates'],7);self.assertEqual(info['game_counter'],8)
        self.assertGreater(backend.released,0);env.close()

    def test_rich_backend_uses_same_encoder_without_gui(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'map.json';path.write_text(json.dumps(scenario()))
            config=dict(action_mode='modern',enemy_bases=[],item_count=0,scenario_file=str(path),env={'reward_mode':'zero'},
                reset=dict(slot=10,state_file=str(path),expected={'health':{'value':1000}}))
            client,pad=Mock(),Mock();client.game_id.return_value='SLUS-20984'
            backend=TelemetryBackend(config,client=client,controller=pad)
            values={f.name:0 for f in backend.fields};values.update(sample());values['virus']=100800;snap=backend._snapshot(values)
            self.assertEqual(snap.diagnostics['player_health'],1000)
            self.assertEqual(snap.diagnostics['player_virus_raw'],100800)
            self.assertEqual(snap.diagnostics['player_virus_percent'],50.)
            self.assertEqual(snap.observation['enemies'].shape,(50,14))
            self.assertEqual(snap.observation['items'].shape,(0,6));self.assertFalse(snap.success)
            backend.config.update(success_condition={'verified':False},failure_condition={'verified':False})
            self.assertFalse(backend._snapshot(values).diagnostics['terminal_signals_verified'])
            backend.close()



    def test_policy_runner_closes_on_inference_failure(self):
        from tools.run_policy import run
        class Policy:
            def reset(self):pass
            def act(self,obs):raise RuntimeError('inference failed')
        backend=FakeBackend();env=OutbreakEnv(backend,reward_mode='zero')
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError,'inference failed'):run(env,Policy(),Path(temp)/'evaluation')
            self.assertTrue(backend.closed)
            self.assertTrue((Path(temp)/'evaluation/evaluation.json').exists())

    def test_evaluation_time_limits_are_not_measured_game_outcomes(self):
        from tools.run_policy import run
        class Verified(FakeBackend):
            def snapshot(self,**kwargs):
                return super().snapshot(diagnostics=dict(terminal_signals_verified=True),**kwargs)
        class Policy:
            def reset(self):pass
            def act(self,obs):return np.zeros(9,dtype=np.int64)
        env=OutbreakEnv(Verified(),max_steps=1,updates_per_action=1,reward_mode='zero',poll_interval=0)
        with tempfile.TemporaryDirectory() as temp:
            report=run(env,Policy(),Path(temp)/'evaluation',episodes=2)
            self.assertEqual(report['outcome_evaluable_episodes'],0)
            self.assertIsNone(report['success_rate'])
            self.assertTrue(all(e['truncated'] and not e['failure'] for e in report['episodes']))


    def test_save_anchor_preparation_does_not_modify_source(self):
        import hashlib,struct,zipfile
        from tools.bootstrap_env_config import prepare
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);state=root/'test.p2s';memory=bytearray(0x2000000)
            for address,fmt,value in [(0x30095A,'H',40),(0x30095C,'H',3),(0x4C5E10,'B',1),
                                      (0x4C6350,'H',2000),(0x4C5E48,'f',123.),(0x4C5E50,'f',456.)]:
                struct.pack_into('<'+fmt,memory,address,value)
            with zipfile.ZipFile(state,'w',compression=zipfile.ZIP_DEFLATED) as archive:archive.writestr('eeMemory.bin',memory)
            before=hashlib.sha256(state.read_bytes()).hexdigest()
            result=prepare(state,root/'config.json')
            self.assertEqual(result['anchor_values']['health'],2000)
            self.assertLess(result['ee_prefix_bytes_decompressed'],6*1024*1024)
            self.assertEqual(before,hashlib.sha256(state.read_bytes()).hexdigest())
            self.assertFalse(json.loads((root/'config.json').read_text())['controls_verified'])
            from src.environment.pcsx2_backend import verify_state_hash
            verify_state_hash({'state_file':str(state),'state_sha256':before})
            with self.assertRaisesRegex(ValueError,'changed'):
                verify_state_hash({'state_file':str(state),'state_sha256':'0'*64})

    def test_zstd_save_prefix_reader(self):
        from contextlib import ExitStack
        import struct
        from types import SimpleNamespace
        from unittest.mock import Mock
        import zlib
        import zstandard
        from tools.bootstrap_env_config import memory_stream
        data = b'known prefix' * 10000
        packed = zstandard.ZstdCompressor().compress(data)
        name = b'eeMemory.bin'
        header = struct.pack('<4s5H3I2H', b'PK\x03\x04', 63, 0, 93, 0, 0,
                             zlib.crc32(data), len(packed), len(data), len(name), 0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'state.p2s'
            path.write_bytes(header + name + packed + b'unrelated next entry')
            before = path.read_bytes()
            archive = Mock()
            info = SimpleNamespace(compress_type=93, header_offset=0, flag_bits=0,
                                   compress_size=len(packed))
            with ExitStack() as stack:
                stream = memory_stream(archive, path, info, stack)
                self.assertEqual(stream.read(128), data[:128])
                self.assertEqual(stream.read(64), data[128:192])
            archive.open.assert_not_called()
            self.assertEqual(path.read_bytes(), before)


if __name__=='__main__':unittest.main()
