"""Per-worker credit, autoreset, cleanup and actual pinned PPO updates."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime
from tools.parallel_vector import ParallelEnvVector


SETTINGS=dict(total_timesteps=32,num_steps=4,num_minibatches=2,update_epochs=1,num_envs=2)


def factory():return make_factory(dict(action_mode='tank'),synthetic=True,action_set='semantic')()


class ParallelPPOTests(unittest.TestCase):
    def test_real_cleanrl_updates_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            runtime=Runtime(factory,root/'first',SETTINGS,synthetic=True,device='cpu',env_factories=[factory,factory])
            result=runtime.run()
            self.assertEqual((result['steps_this_run'],result['updates_this_run']),(32,4))
            self.assertEqual(runtime.namespace['obs'].shape[:2],(4,2))
            first=torch.load(root/'first/last.pt',weights_only=True)
            self.assertTrue(first['optimizer']['state'])
            resumed=Runtime(factory,root/'second',SETTINGS,synthetic=True,device='cpu',env_factories=[factory,factory],resume=root/'first/last.pt')
            self.assertEqual(resumed.run()['steps_this_run'],32)
            last=torch.load(root/'second/last.pt',weights_only=True)
            self.assertEqual(last['global_step'],64)
            self.assertTrue(any(not torch.equal(first['agent'][k],last['agent'][k]) for k in first['agent']))
            self.assertTrue(all(lane.closed for lane in resumed.envs.lanes))
    def test_independent_endings_and_final_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime=Runtime(factory,Path(tmp)/'run',SETTINGS,synthetic=True,device='cpu')
            runtime.args=SimpleNamespace(gamma=.9)
            envs=[factory(),factory()]
            count=[0,0]
            for i,env in enumerate(envs):
                original=env.step
                def step(action,index=i,base=original):
                    obs,reward,_,_,info=base(action);count[index]+=1
                    info['transition_discount']=[.8,.7][index]
                    info['elapsed_reference_units']=[1.,2.][index]
                    return obs,float(index+1),index==0,False,info
                env.step=step
            vector=ParallelEnvVector([lambda:envs[0],lambda:envs[1]],runtime)
            try:
                vector.reset();obs,rewards,terms,truncs,infos=vector.step(np.array([0,1]))
                self.assertEqual(terms.tolist(),[True,False]);self.assertEqual(rewards.tolist(),[1.,2.])
                self.assertIsNotNone(infos['final_observation'][0]);self.assertIsNone(infos['final_observation'][1])
                self.assertEqual(vector.lanes[0].episode_steps,0);self.assertEqual(vector.lanes[1].episode_steps,1)
                self.assertEqual(runtime.transition_discounts,[[.8,.7]])
                self.assertEqual(runtime.episodes[0]['worker'],0)
                vector.step(np.array([0,1]));self.assertEqual(count,[2,2])
                self.assertEqual(vector.lanes[1].episode_return,4.)
            finally:vector.close();runtime.log.close();runtime.metrics.close()
    def test_vector_truncation_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Runtime(factory,Path(tmp)/'run',SETTINGS,synthetic=True,device='cpu')
            r.args=SimpleNamespace(gamma=.9);r.transition_discounts=[[.8,.7,.6]]
            agent=SimpleNamespace(get_value=lambda obs:obs[:,:1])
            actual=r.bootstrap_truncations(agent,'cpu',np.array([1.,2.,3.]),[False,True,False],[True,True,False],
                dict(final_observation=[np.array([10.]),np.array([999.]),None]))
            np.testing.assert_allclose(actual,[9.,2.,3.]);r.log.close();r.metrics.close()
    def test_gae_does_not_cross_worker_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Runtime(factory,Path(tmp)/'run',SETTINGS,synthetic=True,device='cpu')
            r.args=SimpleNamespace(gae_lambda=1.)
            r.transition_discounts=[[.9,.5],[.8,.4]];r.transition_lambda_powers=[[1.,2.],[1.,1.]]
            rewards=torch.tensor([[1.,10.],[2.,20.]])
            advantages,_=r.advantages(rewards,torch.zeros_like(rewards),torch.tensor([[0.,0.],[1.,0.]]),torch.tensor([[3.,4.]]),torch.tensor([0.,1.]))
            np.testing.assert_allclose(advantages.numpy(),[[1.,20.],[4.4,20.]],rtol=1e-6)
            r.log.close();r.metrics.close()
    def test_single_parallel_lane_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Runtime(factory,Path(tmp)/'run',SETTINGS,synthetic=True,device='cpu',env_factories=[factory])
            r.args=SimpleNamespace(gamma=.9);r.transition_discounts=[[.8]]
            agent=SimpleNamespace(get_value=lambda obs:obs[:,:1])
            result=r.bootstrap_truncations(agent,'cpu',np.array([1.]),[False],[True],dict(final_observation=[np.array([10.])]))
            np.testing.assert_allclose(result,[9.]);r.log.close();r.metrics.close()
    def test_vector_discount_shape_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Runtime(factory,Path(tmp)/'run',SETTINGS,synthetic=True,device='cpu')
            r.args=SimpleNamespace(gae_lambda=.9)
            r.transition_discounts=[.9,.9];r.transition_lambda_powers=[1.,1.]
            values=torch.zeros(2,2)
            with self.assertRaisesRegex(RuntimeError,'worker alignment'):r.advantages(values,values,values,torch.zeros(1,2),torch.zeros(2))
            r.log.close();r.metrics.close()
    def test_failure_closes_all_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            envs=[factory(),factory()]
            envs[0].step=lambda action:(_ for _ in ()).throw(RuntimeError('injected worker failure'))
            r=Runtime(factory,Path(tmp)/'run',SETTINGS,synthetic=True,device='cpu',env_factories=[lambda:envs[0],lambda:envs[1]])
            with self.assertRaisesRegex(RuntimeError,'worker fail'):r.run()
            self.assertTrue(all(l.closed for l in r.envs.lanes))
            self.assertEqual(json.loads((Path(tmp)/'run/summary.json').read_text())['status'],'failed')
            rows=[json.loads(line) for line in (Path(tmp)/'run/steps.jsonl').read_text().splitlines()]
            rejected=[row for row in rows if row['kind']=='rejected_policy_step']
            self.assertEqual(len(rejected),1);self.assertIn('injected worker failure',rejected[0]['error'])
            self.assertEqual(rejected[0]['worker'],0)
    def test_stop_marker_closes_all_workers_and_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);stop=root/'STOP';envs=[factory(),factory()]
            original=envs[0].step
            def step(action):
                result=original(action);stop.touch();return result
            envs[0].step=step
            r=Runtime(factory,root/'run',SETTINGS,synthetic=True,device='cpu',stop_file=stop,env_factories=[lambda:envs[0],lambda:envs[1]])
            result=r.run()
            self.assertEqual(result['status'],'stopped');self.assertEqual(result['updates_this_run'],0)
            self.assertTrue(all(l.closed for l in r.envs.lanes));self.assertTrue((root/'run/last.pt').exists())
    def test_resource_guard_closes_all_workers_before_an_update(self):
        from unittest.mock import patch
        from tools.storage_guard import ResourceLimitError
        with tempfile.TemporaryDirectory() as tmp:
            envs=[factory(),factory()]
            for env in envs:env.interface['interaction_clock']='native_poll_gate_v1'
            r=Runtime(factory,Path(tmp)/'run',SETTINGS,device='cpu',env_factories=[lambda:envs[0],lambda:envs[1]])
            def check(force=False):
                if r.interactions>=2:raise ResourceLimitError('injected headroom limit')
            with patch.object(r.storage_guard,'check',side_effect=check):result=r.run()
            self.assertEqual(result['status'],'stopped');self.assertEqual(result['updates_this_run'],0)
            self.assertEqual(result['resource_stop_reason'],'injected headroom limit')
            self.assertTrue(all(l.closed for l in r.envs.lanes))
    def test_partial_construction_closes_created_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Runtime(factory,Path(tmp)/'run',SETTINGS,synthetic=True,device='cpu')
            env=factory();closed=[];original=env.close
            def close():closed.append(True);original()
            env.close=close
            def fail():raise RuntimeError('boot failure')
            with self.assertRaisesRegex(RuntimeError,'boot failure'):ParallelEnvVector([lambda:env,fail],r)
            self.assertTrue(closed);r.log.close();r.metrics.close()


if __name__=='__main__':unittest.main()
