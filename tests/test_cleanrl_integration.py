"""Real upstream CleanRL execution on synthetic environments only."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from src.environment.cleanrl_adapter import CleanRLActionEnv,CleanRLObservationEnv
from src.environment.synthetic import SyntheticEnv
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime,source,UPSTREAM

OVERRIDES=dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1)


class CleanRLTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_resume_keeps_global_annealing_progress(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);factory=make_factory(dict(action_mode='tank'),synthetic=True)
            Runtime(factory,root/'first',OVERRIDES,device='cpu',synthetic=True).run()
            resumed=Runtime(factory,root/'second',OVERRIDES,device='cpu',synthetic=True,resume=root/'first/last.pt')
            resumed.run()
            self.assertAlmostEqual(resumed.namespace['optimizer'].param_groups[0]['lr'],resumed.args.learning_rate*.25)

    def test_checkpoint_cadence_keeps_first_and_final_without_every_update(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            factory=make_factory(dict(action_mode='tank'),synthetic=True)
            with patch('tools.cleanrl_runtime.torch.save',wraps=torch.save) as writer:
                result=Runtime(factory,Path(temp)/'run',dict(OVERRIDES,total_timesteps=16),device='cpu',synthetic=True,checkpoint_seconds=300).run()
            self.assertEqual(result['updates_this_run'],4)
            self.assertEqual(writer.call_count,2)
            self.assertEqual(result['checkpoint_saved_step'],16)

    def test_update_candidates_are_bounded_and_keep_distinct_recoverable_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';factory=make_factory(dict(action_mode='tank'),synthetic=True)
            result=Runtime(factory,root,dict(OVERRIDES,total_timesteps=16),device='cpu',synthetic=True,
                           checkpoint_updates=1,checkpoint_keep=2).run()
            candidates=sorted(root.glob('candidate_*.pt'))
            self.assertEqual([p.name for p in candidates],['candidate_00000003.pt','candidate_00000004.pt'])
            self.assertEqual(len(result['logging']['retained_candidates']),2)
            self.assertEqual(torch.load(candidates[0],weights_only=True)['global_step'],12)
            self.assertEqual(torch.load(candidates[1],weights_only=True)['global_step'],16)
            self.assertEqual((root/'last.pt').read_bytes(),candidates[1].read_bytes())
            self.assertFalse(list(root.glob('*.tmp')))

    def test_resume_rejects_silent_kl_threshold_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);factory=make_factory(dict(action_mode='tank'),synthetic=True)
            Runtime(factory,root/'first',OVERRIDES,device='cpu',synthetic=True).run()
            resumed=Runtime(factory,root/'second',dict(OVERRIDES,target_kl=.01),device='cpu',
                            synthetic=True,resume=root/'first/last.pt')
            with self.assertRaisesRegex(ValueError,'Resume setting mismatch: target_kl'):resumed.run()

    def test_compact_steps_keep_terminal_and_error_diagnostics(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime=Runtime(lambda:None,Path(temp)/'run',OVERRIDES,device='cpu',synthetic=True)
            info=dict(semantic_name='walk',diagnostics=dict(room=3,large='x'*2000))
            for row in [dict(kind='policy_step',step=1,info=info),dict(kind='policy_step',step=2,terminated=True,info=info),dict(kind='rejected_policy_step',step=3,info=info)]:runtime.event(row)
            runtime.log.close();runtime.metrics.close()
            rows=[json.loads(line) for line in (Path(temp)/'run/steps.jsonl').read_text().splitlines()]
            self.assertLess(len(json.dumps(rows[0])),200)
            self.assertEqual(rows[1]['info'],info);self.assertEqual(rows[2]['info'],info)

    def test_raw_tank_encoding_is_lossless_for_every_combination(self):
        env=CleanRLActionEnv(SyntheticEnv())
        self.assertEqual(env.action_space.n,2304)
        for encoded in range(2304):
            self.assertEqual(env.encode_tank(env.action(encoded)),encoded)
        env.close()

    def test_modern_adapter_preserves_sticks_and_button_combinations(self):
        env=CleanRLActionEnv(SyntheticEnv('modern'))
        a=env.action(np.array([.4,-.7,2,-2,0,.1,-.1,1,-1,1]))
        np.testing.assert_allclose(a,[.4,-.7,1,0,0,1,0,1,0,1],atol=1e-6)
        env.close()

    def test_pinned_sources_are_exact_and_licensed(self):
        metadata=json.loads((UPSTREAM/'UPSTREAM.json').read_text())
        for name,entry in metadata['files'].items():
            self.assertEqual(hashlib.sha256((UPSTREAM/name).read_bytes()).hexdigest(),entry['sha256'])
        self.assertIn('MIT',(UPSTREAM/'LICENSE').read_text())
        self.assertEqual(source()[2],metadata['commit'])

    def test_upstream_training_all_interfaces(self):
        for mode,actions in (('tank','raw'),('modern','raw'),('tank','semantic')):
            for sensor in ('state','visual','hybrid'):
                with self.subTest(mode=mode,actions=actions,sensor=sensor),tempfile.TemporaryDirectory() as temp:
                    factory=make_factory(dict(action_mode=mode),synthetic=True,action_set=actions,observation_mode=sensor,history=2)
                    r=Runtime(factory,Path(temp)/'run',OVERRIDES,continuous=mode=='modern',device='cpu',synthetic=True)
                    result=r.run()
                    self.assertEqual(result['updates_this_run'],2)
                    self.assertEqual(result['steps_this_run'],8)
                    self.assertIsNone(result['success_rate'])
                    checkpoint=torch.load(Path(temp)/'run/last.pt',weights_only=True)
                    self.assertEqual(checkpoint['format'],'outbreak.cleanrl.v1')
                    self.assertTrue(checkpoint['optimizer']['state'])
                    if sensor=='visual':self.assertIsNone(checkpoint['interface']['state_schema'])
                    self.assertTrue(list((Path(temp)/'run/tensorboard').glob('events.*')))

    def test_resume_and_interface_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            factory=make_factory(dict(action_mode='tank'),synthetic=True,action_set='semantic',observation_mode='visual',history=2)
            provenance=dict(method='d3rlpy DiscreteBC',scripted_teacher=True)
            Runtime(factory,root/'first',OVERRIDES,device='cpu',synthetic=True,run_config=dict(actor_warm_start=provenance)).run()
            result=Runtime(factory,root/'second',OVERRIDES,device='cpu',synthetic=True,resume=root/'first/last.pt').run()
            self.assertEqual(result['steps_this_run'],8)
            checkpoint=torch.load(root/'second/last.pt',weights_only=True)
            self.assertEqual(checkpoint['global_step'],16)
            self.assertEqual(checkpoint['updates'],4)
            self.assertEqual(checkpoint['configuration']['actor_warm_start'],provenance)
            wrong=make_factory(dict(action_mode='tank'),synthetic=True,action_set='raw',observation_mode='visual',history=2)
            with self.assertRaisesRegex(ValueError,'interface mismatch'):
                Runtime(wrong,root/'wrong',OVERRIDES,device='cpu',resume=root/'first/last.pt').run()
            torch.save(dict(format='outbreak.ppo.v1'),root/'legacy.pt')
            with self.assertRaisesRegex(ValueError,'incompatible'):
                Runtime(factory,root/'legacy',OVERRIDES,resume=root/'legacy.pt')

    def test_truncation_bootstraps_final_observation_only(self):
        with tempfile.TemporaryDirectory() as temp:
            r=Runtime(lambda:None,Path(temp)/'run',OVERRIDES,device='cpu')
            r.args=SimpleNamespace(gamma=.9)
            agent=SimpleNamespace(get_value=lambda x:torch.tensor([[5.]]))
            reward=r.bootstrap_truncations(agent,'cpu',np.array([2.]),[False],[True],dict(final_observation=np.zeros(2)))
            self.assertAlmostEqual(reward[0],6.5)
            self.assertEqual(r.bootstrap_truncations(agent,'cpu',np.array([2.]),[True],[True],{})[0],2)
            r.log.close();r.metrics.close()

    def test_resume_rejects_changed_reward_before_creating_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);factory=make_factory(dict(action_mode='tank'),synthetic=True)
            config=dict(environment=dict(env=dict(reward_mode='game_score',score_scale=.001)))
            Runtime(factory,root/'first',OVERRIDES,device='cpu',synthetic=True,run_config=config).run()
            for label,env in (('mode',dict(reward_mode='outcome')),('scale',dict(reward_mode='game_score',score_scale=1.))):
                with self.subTest(label=label),self.assertRaisesRegex(ValueError,'reward objective mismatch'):
                    Runtime(lambda:self.fail('Mismatched reward must reject before environment creation'),root/label,
                            OVERRIDES,device='cpu',resume=root/'first/last.pt',run_config=dict(environment=dict(env=env)))
                self.assertFalse((root/label).exists())

    def test_stop_and_failure_cleanup(self):
        for failed in (False,True):
            with self.subTest(failed=failed),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);stop=root/'STOP';base=SyntheticEnv()
                env=CleanRLObservationEnv(CleanRLActionEnv(base),base.description,history=1)
                if failed:
                    env.step=lambda a:(_ for _ in ()).throw(RuntimeError('read failed'))
                else:stop.touch()
                r=Runtime(lambda:env,root/'run',OVERRIDES,stop_file=stop,device='cpu')
                if failed:
                    with self.assertRaisesRegex(RuntimeError,'read failed'):r.run()
                else:self.assertEqual(r.run()['status'],'stopped')
                self.assertTrue(base.closed)
                self.assertTrue((root/'run/summary.json').exists())

    def test_neutral_gap_outcome_is_not_an_actor_reward(self):
        base=SyntheticEnv()
        base.synchronize=lambda:(base.observation(),1234.,True,False,dict(success=True,failure=False))
        env=CleanRLObservationEnv(CleanRLActionEnv(base),base.description,history=1)
        with tempfile.TemporaryDirectory() as temp:
            r=Runtime(lambda:env,Path(temp)/'run',OVERRIDES,device='cpu',synthetic=True)
            result=r.run()
            self.assertEqual(result['episodes'][0]['source'],'neutral_optimizer_gap')
            self.assertGreater(result['episodes'][0]['return_'],1230)
            self.assertLess(float(r.namespace['rewards'].max()),2)

    def test_verified_flags_do_not_make_time_limits_measured_game_failures(self):
        base=SyntheticEnv()
        base.step=lambda action:(base.observation(),0.,False,True,dict(success=False,failure=False,
            truncation_reason='step_limit',diagnostics=dict(terminal_signals_verified=True)))
        env=CleanRLObservationEnv(CleanRLActionEnv(base),base.description,history=1)
        with tempfile.TemporaryDirectory() as temp:
            result=Runtime(lambda:env,Path(temp)/'run',OVERRIDES,device='cpu').run()
            self.assertIsNone(result['success_rate'])
            self.assertTrue(result['episodes'])
            self.assertTrue(all(e['truncated'] and not e['failure'] for e in result['episodes']))

    def test_midrun_stop_saves_and_releases(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);stop=root/'STOP';base=SyntheticEnv()
            env=CleanRLObservationEnv(CleanRLActionEnv(base),base.description,history=1)
            step=env.step
            def stop_after_step(action):
                result=step(action);stop.touch();return result
            env.step=stop_after_step
            result=Runtime(lambda:env,root/'run',OVERRIDES,device='cpu',stop_file=stop).run()
            self.assertEqual(result['status'],'stopped')
            self.assertEqual(result['steps_this_run'],1)
            self.assertEqual(result['updates_this_run'],0)
            self.assertTrue(base.closed)
            self.assertTrue((root/'run/last.pt').exists())

    def test_counter_timeout_aborts_instead_of_learning_from_it(self):
        base=SyntheticEnv()
        base.step=lambda a:(base.observation(),0.,False,True,dict(truncation_reason='counter_timeout'))
        env=CleanRLObservationEnv(CleanRLActionEnv(base),base.description,history=1)
        with tempfile.TemporaryDirectory() as temp:
            r=Runtime(lambda:env,Path(temp)/'run',OVERRIDES,device='cpu')
            with self.assertRaises(TimeoutError):r.run()
            self.assertEqual(r.updates,0)
            self.assertTrue(base.closed)
            rejected=[json.loads(x) for x in (Path(temp)/'run/steps.jsonl').read_text().splitlines()]
            self.assertEqual(rejected[-1]['kind'],'rejected_policy_step')
            self.assertEqual(rejected[-1]['info']['truncation_reason'],'counter_timeout')

    def test_cuda_cleanrl_execution(self):
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        for mode,actions in (('tank','raw'),('modern','raw'),('tank','semantic')):
            with tempfile.TemporaryDirectory() as temp:
                factory=make_factory(dict(action_mode=mode),synthetic=True,action_set=actions,observation_mode='hybrid',history=1)
                result=Runtime(factory,Path(temp)/'run',OVERRIDES,continuous=mode=='modern',device='cuda',synthetic=True).run()
                self.assertEqual(result['device'],'cuda')
                self.assertEqual(result['updates_this_run'],2)
        torch.cuda.synchronize()

    def test_failed_checkpoint_preserves_previous_file_and_removes_partial_write(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);factory=make_factory(dict(action_mode='tank'),synthetic=True)
            save=torch.save;calls=[]
            def fail_second(value,path,*args,**kwargs):
                calls.append(path)
                if len(calls)==2:
                    Path(path).write_bytes(b'partial');raise OSError(28,'disk full')
                return save(value,path,*args,**kwargs)
            runtime=Runtime(factory,root/'run',OVERRIDES,device='cpu',synthetic=True)
            with patch('tools.cleanrl_runtime.torch.save',side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError,'last good checkpoint preserved'):runtime.run()
            self.assertEqual(len(calls),2)
            self.assertFalse((root/'run/last.pt.tmp').exists())
            self.assertEqual(torch.load(root/'run/last.pt',weights_only=True)['global_step'],4)
            summary=json.loads((root/'run/summary.json').read_text())
            self.assertEqual(summary['status'],'failed');self.assertEqual(summary['checkpoint_saved_step'],4)

    def test_completed_run_does_not_duplicate_its_final_checkpoint_write(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            factory=make_factory(dict(action_mode='tank'),synthetic=True)
            save=torch.save
            with patch('tools.cleanrl_runtime.torch.save',wraps=save) as writer:
                result=Runtime(factory,Path(temp)/'run',OVERRIDES,device='cpu',synthetic=True).run()
            self.assertEqual(writer.call_count,2)
            self.assertEqual(result['checkpoint_saved_step'],8)

    def test_checkpoint_space_preflight_stops_before_writing(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            factory=make_factory(dict(action_mode='tank'),synthetic=True)
            with patch('tools.cleanrl_runtime.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(RuntimeError,'Insufficient free disk space'):
                    Runtime(factory,Path(temp)/'run',OVERRIDES,device='cpu',synthetic=True).run()
            self.assertFalse((Path(temp)/'run/last.pt').exists())

    def test_resource_stop_saves_checkpoint_and_closes_environment(self):
        from unittest.mock import patch
        from tools.storage_guard import StorageGuard
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=SyntheticEnv()
            env=CleanRLObservationEnv(CleanRLActionEnv(base),base.description,history=1)
            runtime=Runtime(lambda:env,root/'run',OVERRIDES,device='cpu',synthetic=True)
            runtime.storage_guard=StorageGuard(root/'run',max_log_bytes=1)
            with patch('tools.storage_guard.windows_memory',return_value=None):result=runtime.run()
            self.assertEqual(result['status'],'stopped')
            self.assertIn('log budget',result['resource_stop_reason'])
            self.assertEqual(result['steps_this_run'],0)
            self.assertTrue(base.closed)
            self.assertEqual(torch.load(root/'run/last.pt',weights_only=True)['global_step'],0)
