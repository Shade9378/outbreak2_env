import copy
import json
from pathlib import Path
import tempfile
import unittest
from src.environment.parallel_instance import validate_parallel_endpoint
from tools.benchmark_parallel_sampler import clone_instance,compare,PROJECT


class ParallelSamplerTests(unittest.TestCase):
    def test_legacy_endpoint_and_unregistered_ports(self):
        validate_parallel_endpoint({'port':28111})
        with self.assertRaisesRegex(ValueError,'Unregistered'):
            validate_parallel_endpoint({'port':28121})

    def test_registered_clones_have_separate_ports_inputs_and_reset_files(self):
        base=(PROJECT/'derived/verification').resolve()
        with tempfile.TemporaryDirectory(prefix='parallel_test_',dir=base) as folder:
            root=Path(folder).resolve();self.assertTrue(root.is_relative_to(base))
            source=root/'source/PCSX2'
            for name in ('inis','bios','memcards','inputprofiles','gamesettings','sstates'):
                (source/name).mkdir(parents=True,exist_ok=True)
            (source/'inis/PCSX2.ini').write_text('[Folders]\nBios=bios\n[EmuCore]\nPINESlot=28111\n[UI]\nPauseOnFocusLoss=false\n')
            state=source/'sstates/test.03.p2s';state.write_bytes(b'private test state')
            (source/'bios/test.bin').write_bytes(b'fake BIOS')
            template=dict(application_data_path=str(source),executable=str(PROJECT/'derived/pcsx2_input_isolated/pcsx2-qt.exe'))
            config=dict(reset=dict(state_file=str(state)),local_pad={},input_guard={})
            manifests=[clone_instance(template,config,root/f'worker_{i}',i) for i in (0,1)]
            configs=[json.loads(Path(m['environment_config']).read_text()) for m in manifests]
            for cfg in configs:validate_parallel_endpoint(cfg)
            self.assertNotEqual(configs[0]['local_pad']['name'],configs[1]['local_pad']['name'])
            self.assertNotEqual(configs[0]['port'],configs[1]['port'])
            self.assertNotEqual(configs[0]['reset']['state_file'],configs[1]['reset']['state_file'])
            self.assertEqual(state.read_bytes(),b'private test state')
            bad=copy.deepcopy(configs[0]);bad['port']=28122
            with self.assertRaisesRegex(ValueError,'port mismatch'):validate_parallel_endpoint(bad)
            bad=copy.deepcopy(configs[0]);bad['reset']['state_file']=str(state)
            with self.assertRaisesRegex(ValueError,'reset is outside'):validate_parallel_endpoint(bad)

    def test_comparison_rejects_any_observation_reward_or_timing_difference(self):
        reference=[dict(observation=[0.,1.],reward=2.,elapsed_updates=4,room=3)]
        self.assertTrue(compare(reference,copy.deepcopy(reference)))
        for key,value in [('reward',3.),('elapsed_updates',5),('observation',[0.,1.00001])]:
            changed=copy.deepcopy(reference);changed[0][key]=value
            self.assertFalse(compare(reference,changed))


if __name__=='__main__':unittest.main()
