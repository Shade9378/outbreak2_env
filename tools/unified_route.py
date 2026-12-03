"""Single-policy whole-route resets with an explicit shared episode budget."""
import copy
import numpy as np


def configure(config):
    result=copy.deepcopy(config)
    if result.get('frozen_pickup_prefix'):raise ValueError('Unified route cannot contain a frozen prefix')
    task=result['learning_objective']['task']
    goal=task['success_mode']
    if result['reset']['slot']!=3 or goal not in ('restaurant_exit','zoo_entry'):
        raise ValueError('Unified route requires save 3 and a qualified exit or zoo entry')
    if not result.get('unified_route'):
        if goal!='restaurant_exit':raise ValueError('Unified zoo transfer requires a unified restaurant policy')
        previous=task['horizon'];task['horizon']=2*previous
        result['unified_route']=dict(version='single_policy_save3_to_exit_v1',previous_horizon=previous,
            horizon=task['horizon'],scope='All entry, pickup/read and exit actions enter PPO',policy_switching=False)
    elif result['unified_route'].get('version')=='single_policy_save3_to_exit_v1' and goal=='zoo_entry':
        previous=result['unified_route']['horizon'];task['horizon']+=previous
        result['unified_route']=dict(version='single_policy_save3_to_zoo_v1',previous_horizon=previous,
            horizon=task['horizon'],previous_goal='restaurant_exit',
            scope='All entry, pickup/read, exit and gate actions enter PPO',policy_switching=False)
    elif result['unified_route'].get('version') not in ('single_policy_save3_to_exit_v1','single_policy_save3_to_zoo_v1'):
        raise ValueError('Unknown unified route protocol')
    if (result['unified_route']['version']=='single_policy_save3_to_zoo_v1')!=(goal=='zoo_entry'):
        raise ValueError('Unified route protocol and task goal differ')
    if task['horizon']!=result['unified_route']['horizon']:raise ValueError('Unified route horizon differs from protocol')
    return result


def proof_supports_task(proven,current):
    previous=copy.deepcopy(proven);target=copy.deepcopy(current)
    old_horizon=previous.pop('horizon');new_horizon=target.pop('horizon')
    return previous==target and new_horizon>=old_horizon


class UnifiedRoute:
    def __init__(self,env,goal='restaurant_exit'):
        if env.interface.get('frozen_pickup_prefix'):raise ValueError('Unified route cannot switch policies')
        if goal not in ('restaurant_exit','zoo_entry'):raise ValueError('Unknown unified route goal')
        self.env=env;self.closed=False;self.goal=goal
    def __getattr__(self,name):return getattr(self.env,name)
    def enrich(self,info):
        if info.get('frozen_prefix'):raise RuntimeError('Unexpected frozen prefix in unified route')
        return dict(info,learning_scope='unified_save3_to_'+self.goal,frozen_prefix=None)
    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs);d=info['diagnostics']
        if d.get('room')!=3 or d.get('notebook_gate',{}).get('notebook_owned') is not False:
            raise RuntimeError('Unified policy must start outside without notebook ownership')
        return obs,self.enrich(info)
    def step(self,action):
        obs,reward,term,trunc,info=self.env.step(np.int64(action))
        return obs,reward,term,trunc,self.enrich(info)
    def close(self):
        if not self.closed:self.closed=True;self.env.close()
