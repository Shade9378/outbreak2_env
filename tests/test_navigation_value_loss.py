"""Value-scale clipping, loss-setting resumes and bounded credit instrumentation."""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime
from tools.compare_turning_ppo import learning_settings


class NavigationValueLossTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_unclipped_value_loss_retains_needed_gradient(self):
        gradients=[]
        for clipped in (True,False):
            value=torch.tensor([-1.],requires_grad=True)
            target=torch.tensor([-30.]);old=torch.tensor([0.])
            plain=(value-target).square()
            limited=(old+(value-old).clamp(-.2,.2)-target).square()
            loss=.5*(torch.maximum(plain,limited) if clipped else plain).mean()
            loss.backward();gradients.append(value.grad.item())
        self.assertEqual(gradients[0],0.)
        self.assertGreater(gradients[1],0.)

    def test_v3_only_changes_value_clip_setting(self):
        a,pa=learning_settings(Path('data/tasks/restaurant_door_reward_v2.json'))
        b,pb=learning_settings(Path('data/tasks/restaurant_door_reward_v3.json'))
        self.assertEqual(a,b)
        self.assertEqual(pa,{key:value for key,value in pb.items() if key!='clip_vloss'})
        self.assertIs(pb['clip_vloss'],False)

    def test_real_pinned_loss_hooks_and_credit_records_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            runtime=Runtime(make_factory(dict(action_mode='tank'),synthetic=True),output,
                dict(total_timesteps=8,num_steps=4,num_minibatches=1,update_epochs=1,clip_vloss=False),
                device='cpu',synthetic=True,run_config=dict(optimization_diagnostics=True))
            result=runtime.run()
            self.assertEqual(result['status'],'complete')
            metrics=[json.loads(line) for line in (output/'updates.jsonl').read_text().splitlines()]
            self.assertEqual(len(metrics),2)
            self.assertIn('optimization_actor_gradient_norm_mean',metrics[0])
            self.assertEqual(metrics[0]['optimization_value_clip_selected_fraction_mean'],0.)
            self.assertGreater(metrics[0]['optimization_joint_grad_clip_scale_mean'],0.)
            records=[json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
            credits=[row for row in records if row['kind']=='credit_assignment']
            self.assertEqual(len(credits),8)
            self.assertEqual([row['step'] for row in credits],list(range(1,9)))
            saved=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
            self.assertIs(saved['arguments']['clip_vloss'],False)

    def test_resume_rejects_silent_value_loss_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);factory=make_factory(dict(action_mode='tank'),synthetic=True)
            common=dict(total_timesteps=4,num_steps=4,num_minibatches=1,update_epochs=1)
            Runtime(factory,root/'first',dict(common,clip_vloss=False),device='cpu',synthetic=True).run()
            with self.assertRaisesRegex(ValueError,'clip_vloss'):
                Runtime(factory,root/'bad',dict(common,clip_vloss=True),device='cpu',synthetic=True,
                    resume=root/'first/last.pt').run()
            result=Runtime(factory,root/'good',dict(common,clip_vloss=False),device='cpu',synthetic=True,
                resume=root/'first/last.pt').run()
            self.assertEqual(result['status'],'complete')


    def test_clipped_loss_diagnostics_and_pose_logs_work_together(self):
        from src.environment.cleanrl_adapter import CleanRLActionEnv
        from src.environment.navigation_curriculum import PoseOnlyObservationEnv
        from tests.test_learning_fixes import DictionaryEnv
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            def factory():
                raw=DictionaryEnv()
                return PoseOnlyObservationEnv(CleanRLActionEnv(raw),raw.description)
            Runtime(factory,output,dict(total_timesteps=4,num_steps=4,num_minibatches=1,
                update_epochs=1,clip_vloss=True),device='cpu',synthetic=True,
                run_config=dict(optimization_diagnostics=True)).run()
            records=[json.loads(line) for line in (output/'steps.jsonl').read_text().splitlines()]
            credits=[row for row in records if row['kind']=='credit_assignment']
            self.assertEqual(len(credits),4)
            self.assertTrue(all(len(row['navigation_pose'])==7 for row in credits))
            policies=[row for row in records if row['kind']=='policy_step']
            self.assertTrue(all(len(row['navigation_pose'])==7 for row in policies))
            metrics=json.loads((output/'updates.jsonl').read_text().splitlines()[0])
            fraction=metrics['optimization_value_clip_selected_fraction_mean']
            self.assertGreaterEqual(fraction,0.)
            self.assertLessEqual(fraction,1.)


if __name__=='__main__':unittest.main()
