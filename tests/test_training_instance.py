import configparser
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch,Mock

from src.environment.input_guard import validate_input_guard
from tools.prepare_training_instance import prepare,read_ini
from tools.train_session import start_instance,validate_instance_config,configure_speed


def fixture(root):
    source=root/'source'
    for folder in ('inis','bios','memcards','sstates','inputprofiles'):(source/folder).mkdir(parents=True)
    (source/'bios/bios.bin').write_bytes(b'bios')
    (source/'memcards/Mcd001.ps2').write_bytes(b'original-card')
    state=source/'sstates/game.03.p2s';state.write_bytes(b'original-save')
    settings='''[UI]
StartPaused = true
[Folders]
Bios = bios
MemoryCards = memcards
[Filenames]
BIOS = bios.bin
[EmuCore]
PINESlot = 28011
[Framerate]
NominalScalar = 1
[MemoryCards]
Slot1_Filename = Mcd001.ps2
[InputSources]
SDL = true
DInput = true
XInput = true
[Pad1]
Type = DualShock2
Cross = SDL-0/A
'''
    (source/'inis/PCSX2.ini').write_text(settings)
    channels=dict(Up='DPadUp',Down='DPadDown',Left='DPadLeft',Right='DPadRight',Cross='A',Circle='B',Square='X',
        Triangle='Y',L1='LeftShoulder',R1='RightShoulder',L2='+LeftTrigger',R2='+RightTrigger',Start='Start',
        Select='Back',LUp='-LeftY',LDown='+LeftY',LLeft='-LeftX',LRight='+LeftX')
    text='[Pad]\nMultitapPort1 = false\n[Pad1]\nType = DualShock2\n'
    text+=''.join(f'{k} = XInput-0/{v}\n' for k,v in channels.items())
    (source/'inputprofiles/Outbreak_Bot_Probe.ini').write_text(text)
    exe=root/'pcsx2.exe';exe.write_bytes(b'existing-executable')
    iso=root/'game.iso';iso.write_bytes(b'existing-game')
    config=root/'config.json';config.write_text(json.dumps(dict(reset=dict(state_file=str(state)))))
    return source,exe,iso,config,settings


class TrainingInstanceTests(unittest.TestCase):
    def test_launcher_leaves_loading_to_verified_backend_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,exe,iso,config,settings=fixture(root)
            manifest=prepare(source,exe,iso,config,root/'private')
            process=Mock();process.poll.return_value=None
            client=Mock();client.game_id.return_value='SLUS-20984'
            with patch('tools.train_session.socket.socket') as socket_type,patch('tools.train_session.subprocess.Popen',return_value=process) as launch,patch('tools.train_session.PineClient',return_value=client):
                socket_type.return_value.__enter__.return_value.connect_ex.return_value=1
                self.assertIs(start_instance(manifest),process)
            self.assertNotIn('-statefile',launch.call_args.args[0])
            self.assertTrue(json.loads(Path(manifest['environment_config']).read_text())['reset']['verify_clock_reload'])
            self.assertEqual((source/'inis/PCSX2.ini').read_text(),settings)

    def test_mute_applies_to_private_normal_and_fast_forward_audio(self):
        from tools.train_session import mute_private_audio
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,exe,iso,config,settings=fixture(root)
            manifest=prepare(source,exe,iso,config,root/'private')
            mute_private_audio(manifest)
            audio=read_ini(Path(manifest['application_data_path'])/'inis/PCSX2.ini')['SPU2/Output']
            self.assertEqual(audio['OutputMuted'],'true');self.assertEqual(audio['StandardVolume'],'0');self.assertEqual(audio['FastForwardVolume'],'0')
            self.assertEqual((source/'inis/PCSX2.ini').read_text(),settings)

    def test_speed_changes_only_private_settings_and_uncapped_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,exe,iso,config,settings=fixture(root)
            manifest=prepare(source,exe,iso,config,root/'private')
            private=Path(manifest['application_data_path'])/'inis/PCSX2.ini'
            for speed in (.05,.1,.25,.5,1,1.5,*range(2,11)):
                with self.subTest(speed=speed):
                    self.assertFalse(configure_speed(manifest,speed))
                    self.assertEqual(read_ini(private)['Framerate']['NominalScalar'],str(speed))
            for speed in (0,10.01,11,50,100):
                with self.subTest(speed=speed):
                    self.assertTrue(configure_speed(manifest,speed))
                    self.assertEqual(read_ini(private)['Framerate']['NominalScalar'],'1')
            self.assertEqual((source/'inis/PCSX2.ini').read_text(),settings)
            for speed in (-1,101,float('inf'),float('nan')):
                with self.subTest(invalid=speed),self.assertRaises(ValueError):configure_speed(manifest,speed)
    def test_private_overrides_cannot_load_source_save_or_contact_main_emulator(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,exe,iso,config,_=fixture(root)
            manifest=prepare(source,exe,iso,config,root/'private')
            owned=json.loads(Path(manifest['environment_config']).read_text())
            validate_instance_config(manifest,owned)
            wrong=json.loads(json.dumps(owned));wrong['port']=28011
            with self.assertRaisesRegex(ValueError,'port differs'):validate_instance_config(manifest,wrong)
            wrong=json.loads(json.dumps(owned));wrong['reset']['state_file']=str(source/'sstates/game.03.p2s')
            with self.assertRaisesRegex(ValueError,'inside owned'):validate_instance_config(manifest,wrong)
            wrong=json.loads(json.dumps(owned));wrong['input_guard']['settings_file']=str(source/'inis/PCSX2.ini')
            with self.assertRaisesRegex(ValueError,'owned settings'):validate_instance_config(manifest,wrong)

    def test_named_episode_profile_retains_evidence_and_long_horizon(self):
        from src.environment.episode_signals import PROFILE
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,exe,iso,config,_=fixture(root)
            manifest=prepare(source,exe,iso,config,root/'private',episode_profile=PROFILE)
            env=json.loads(Path(manifest['environment_config']).read_text())
            self.assertIn('no positive live full clear',env['episode_profile']['verification_basis']['success'])
            self.assertEqual(env['env']['reward_mode'],'game_score')
            self.assertEqual(env['env']['max_steps'],60000)
            self.assertFalse(env['controls_verified'])

    def test_private_data_and_mapping_preserve_original_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,exe,iso,config,settings=fixture(root)
            output=root/'private';manifest=prepare(source,exe,iso,config,output)
            application=Path(manifest['application_data_path'])
            self.assertEqual((source/'inis/PCSX2.ini').read_text(),settings)
            self.assertEqual((application/'memcards/Mcd001.ps2').read_bytes(),b'original-card')
            (application/'memcards/Mcd001.ps2').write_bytes(b'private-change')
            self.assertEqual((source/'memcards/Mcd001.ps2').read_bytes(),b'original-card')
            self.assertEqual((source/'sstates/game.03.p2s').read_bytes(),b'original-save')
            env=json.loads(Path(manifest['environment_config']).read_text())
            self.assertFalse(env['controls_verified']);self.assertEqual(env['port'],28111)
            validate_input_guard(env,0)
            with self.assertRaisesRegex(RuntimeError,'index differs'):validate_input_guard(env,1)
            ini=read_ini(env['input_guard']['settings_file']);ini['Pad1']['Cross']='SDL-0/A'
            with Path(env['input_guard']['settings_file']).open('w') as f:ini.write(f)
            with self.assertRaisesRegex(RuntimeError,'binding mismatch'):validate_input_guard(env,0)
            with self.assertRaisesRegex(ValueError,'already exists'):prepare(source,exe,iso,config,output)

    def test_occupied_port_never_launches_or_kills_an_emulator(self):
        with patch('tools.train_session.socket.socket') as socket_type,patch('tools.train_session.subprocess.Popen') as launch:
            socket_type.return_value.__enter__.return_value.connect_ex.return_value=0
            with self.assertRaisesRegex(RuntimeError,'already in use'):start_instance({'port':28111})
            launch.assert_not_called()

    def test_round_nondivisible_requested_steps_to_complete_rollouts(self):
        from tools import train_online
        with tempfile.TemporaryDirectory() as directory:
            args=['train_online','--synthetic','--steps','500000','--output',str(Path(directory)/'run'),
                '--stop-file',str(Path(directory)/'STOP')]
            with patch('sys.argv',args),patch.object(train_online,'Runtime') as runtime,patch('sys.stdout',new_callable=io.StringIO) as output:
                runtime.return_value.run.return_value={};train_online.main()
                self.assertEqual(runtime.call_args.args[2]['total_timesteps'],500096)
                self.assertIn('rounding up',output.getvalue())
