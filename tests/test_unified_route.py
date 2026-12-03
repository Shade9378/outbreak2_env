import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from gymnasium import spaces
from tools.unified_route import configure,proof_supports_task,UnifiedRoute
from tools.cleanrl_runtime import Runtime


class RouteEnv:
    observation_space=spaces.Box(-np.inf,np.inf,(90,),np.float32)
    action_space=spaces.Discrete(7)
    interface=dict(encoder='legacy',action_count=7,action_catalog=dict(actions=[dict(name=str(i)) for i in range(7)]))
    def __init__(self):self.steps=0;self.closed=False;self.resets=0
    def info(self):
        return dict(game_counter=self.steps,total_elapsed_updates=4,transition_discount=.99,task_success=self.steps==3,
            diagnostics=dict(room=3 if self.steps in (0,3) else 1,player_health=2000,
                notebook_gate=dict(notebook_owned=self.steps>=2)))
    def reset(self,**kwargs):self.steps=0;self.resets+=1;return np.zeros(90,np.float32),self.info()
    def step(self,action):
        self.steps+=1;return np.zeros(90,np.float32),10.*self.steps,self.steps==3,False,self.info()
    def close(self):self.closed=True


class UnifiedRouteTests(unittest.TestCase):
    def test_zoo_transfer_adds_gate_budget_and_preserves_source(self):
        source=configure(dict(reset=dict(slot=3),learning_objective=dict(task=dict(success_mode='restaurant_exit',horizon=1536))))
        before=copy.deepcopy(source);target=copy.deepcopy(source)
        target['learning_objective']['task']=dict(success_mode='zoo_entry',horizon=1536,bonuses={'zoo_entry':1})
        result=configure(target)
        self.assertEqual(source,before);self.assertEqual(target['learning_objective']['task']['horizon'],1536)
        self.assertEqual(result['learning_objective']['task']['horizon'],4608)
        self.assertEqual(result['learning_objective']['task']['bonuses'],{'zoo_entry':1})
        self.assertEqual(configure(result),result)
        self.assertEqual(UnifiedRoute(RouteEnv(),goal='zoo_entry').reset()[1]['learning_scope'],'unified_save3_to_zoo_entry')
        result['learning_objective']['task']['horizon']=1536
        with self.assertRaisesRegex(ValueError,'horizon'):configure(result)

    def test_longer_whole_route_budget_preserves_reward_and_resume_budget(self):
        original=dict(reset=dict(slot=3),learning_objective=dict(task=dict(success_mode='restaurant_exit',horizon=1536,bonuses={'exit':1})))
        before=copy.deepcopy(original);result=configure(original)
        self.assertEqual(original,before);self.assertEqual(result['learning_objective']['task']['horizon'],3072)
        self.assertEqual(configure(result),result)
        self.assertTrue(proof_supports_task(original['learning_objective']['task'],result['learning_objective']['task']))
        result['learning_objective']['task']['bonuses']['exit']=2
        self.assertFalse(proof_supports_task(original['learning_objective']['task'],result['learning_objective']['task']))
        self.assertFalse(proof_supports_task(dict(horizon=3072),dict(horizon=1536)))
        with self.assertRaisesRegex(ValueError,'frozen'):configure(dict(before,frozen_pickup_prefix={'checkpoint':'teacher'}))

    def test_real_cleanrl_collects_entry_pickup_and_exit_in_one_policy_rollout(self):
        with tempfile.TemporaryDirectory() as tmp:
            envs=[]
            def factory():
                raw=RouteEnv();envs.append(raw);return UnifiedRoute(raw)
            runtime=Runtime(factory,Path(tmp)/'run',dict(total_timesteps=6,num_steps=3,num_minibatches=1,update_epochs=1),
                synthetic=True,device='cpu',env_factories=[factory,factory])
            result=runtime.run()
            self.assertEqual(result['steps_this_run'],6);self.assertEqual(result['updates_this_run'],1)
            self.assertEqual(len(result['episodes']),2)
            self.assertTrue(all(e['steps']==3 and e['return_']==60. and e['frozen_prefix'] is None and
                e['learning_scope']=='unified_save3_to_restaurant_exit' for e in result['episodes']))
            self.assertTrue(all(e.closed and e.resets==2 for e in envs))

    def test_reset_cannot_skip_pickup_or_inherit_teacher(self):
        raw=RouteEnv();raw.interface=dict(raw.interface,frozen_pickup_prefix={'checkpoint':'teacher'})
        with self.assertRaisesRegex(ValueError,'switch policies'):UnifiedRoute(raw)
        raw=RouteEnv();env=UnifiedRoute(raw);raw.reset=lambda **kwargs:(np.zeros(90,np.float32),dict(diagnostics=dict(room=1,notebook_gate=dict(notebook_owned=True))))
        with self.assertRaisesRegex(RuntimeError,'start outside'):env.reset()


if __name__=='__main__':unittest.main()
