"""Bounded potential rewards and explicit navigation calibration tasks."""
import math
import gymnasium as gym


class LearningObjective(gym.Wrapper):
    def __init__(self,env,config):
        super().__init__(env);self.config=dict(config);self.previous=0.;self.seen=0;self.steps=0
        self.gamma=float(config.get('gamma',.99));self.reference=float(config.get('reference_updates',30))
        self.scale=float(config.get('potential_scale',.25));self.task=config.get('task')
        self.success_mode=(self.task or {}).get('success_mode','proximity_or_room')
        if self.success_mode not in ('proximity_or_room','room_entry'):
            raise ValueError('Unknown navigation success mode')
        if self.success_mode=='room_entry' and (not isinstance(self.task.get('success_room'),str) or
                self.task['success_room']==self.task.get('room')):
            raise ValueError('Room entry requires a distinct target room')
        self.navigation_reward=config.get('navigation_reward','potential_v1')
        self.cost_rate=float(config.get('navigation_cost_per_second',.001))
        self.reward_scale=float(config.get('reward_scale',1.))
        cost_modes=('distance_cost_v1','distance_cost_potential_v2')
        if not math.isfinite(self.reward_scale) or self.reward_scale<=0:raise ValueError('Reward scale must be finite and positive')
        if self.navigation_reward not in ('potential_v1',)+cost_modes or not math.isfinite(self.cost_rate) or self.cost_rate<=0:
            raise ValueError('Invalid navigation reward configuration')
        if self.navigation_reward!='potential_v1' and not self.task:raise ValueError('Navigation cost requires an explicit task')
        if self.navigation_reward in cost_modes and (not 0<self.gamma<1 or self.cost_rate>-math.log(self.gamma)):
            raise ValueError('Navigation cost must have gamma<1 and rate<=-log(gamma), keeping total discounted cost below the failure penalty')
        if self.navigation_reward in cost_modes:self.config['navigation_cost_per_second']=self.cost_rate
        if self.navigation_reward=='distance_cost_potential_v2' and self.scale<=0:
            raise ValueError('Dense navigation requires positive potential scale')
        self.event_denominator=None
        self.verified_mask=0;self.verified_scenario=None
        if config.get('event_potential'):
            evidence=config.get('verified_objectives',{})
            if evidence.get('schema')!='outbreak.verified_objectives.v1' or not isinstance(evidence.get('scenario'),int) or not evidence.get('bits'):
                raise ValueError('Event shaping requires a verified objective whitelist')
            self.verified_scenario=evidence['scenario']
            for bit in evidence['bits']:
                index=bit.get('index')
                if not isinstance(index,int) or not 0<=index<64 or bit.get('verified') is not True or not bit.get('meaning') or not bit.get('evidence'):
                    raise ValueError('Each objective bit needs a verified meaning and evidence')
                self.verified_mask|=1<<index
        if not all(math.isfinite(v) for v in (self.gamma,self.reference,self.scale)) or not 0<self.gamma<=1 or self.reference<=0 or not 0<=self.scale<=.5:raise ValueError('Invalid bounded reward configuration')
        if self.task and (self.task.get('kind')!='reach_location' or len(self.task.get('position',[]))!=2 or
                not all(math.isfinite(v) for v in self.task['position']) or not isinstance(self.task.get('room'),str) or
                not math.isfinite(self.task.get('radius',0)) or self.task.get('radius',0)<=0 or not isinstance(self.task.get('horizon'),int) or self.task['horizon']<1 or
                not math.isfinite(self.task.get('distance_scale',1000)) or self.task.get('distance_scale',1000)<=0):
            raise ValueError('Invalid explicit navigation task')

    def potential(self,observation,info):
        if self.task:
            player=observation['player'];valid=observation['player_valid']
            if not (valid[0] and valid[2] and math.isfinite(float(player[0])) and math.isfinite(float(player[2]))):
                if self.steps==0:raise RuntimeError('Navigation task reset position unavailable')
                return self.previous,float('inf')
            position=[float(player[0])*10000,float(player[2])*10000]
            distance=math.dist(position,self.task['position'])
            if not observation['room_valid'][0]:
                if self.steps==0:raise RuntimeError('Navigation task reset room unavailable')
                return self.previous,float('inf')
            rid='%03d%02d%02d'%tuple(round(float(v)*1000) for v in observation['room'])
            if rid!=self.task['room']:
                if self.steps==0:raise RuntimeError('Navigation task reset room differs from target room')
                return self.previous,float('inf')
            if self.navigation_reward=='distance_cost_potential_v2':
                return self.scale/(1.+distance/float(self.task.get('distance_scale',1000))),distance
            return -self.scale*min(distance/float(self.task.get('distance_scale',1000)),1.),distance
        event=info.get('diagnostics',{}).get('objective_events')
        if self.config.get('event_potential',False):
            if not event or not event['valid'] or event.get('scenario')!=self.verified_scenario:
                if self.event_denominator is None:raise RuntimeError('Verified objective event metadata unavailable at reset')
                return self.scale*self.seen.bit_count()/self.verified_mask.bit_count(),None
            if self.event_denominator is not None and event['denominator']!=self.event_denominator:raise RuntimeError('Objective family changed during episode')
            self.event_denominator=event['denominator']
            self.seen|=event['bits']&self.verified_mask
            return self.scale*self.seen.bit_count()/self.verified_mask.bit_count(),None
        return 0.,None

    def reset(self,**kwargs):
        observation,info=self.env.reset(**kwargs);self.seen=0;self.steps=0;self.event_denominator=None
        self.previous,distance=self.potential(observation,info)
        self.best_distance=distance if distance is not None and math.isfinite(distance) else None
        self.previous_density=self.distance_density(distance) if distance is not None else 0.
        return observation,dict(info,learning_objective=self.config)

    def distance_density(self,distance):
        if not math.isfinite(distance):return self.previous_density
        return distance/(distance+float(self.task.get('distance_scale',1000)))

    def step(self,action):
        return self.process(*self.env.step(action),count_step=True)

    def process(self,observation,base,term,trunc,info,*,count_step):
        if count_step:self.steps+=1
        duration=float(info['total_elapsed_updates'])
        if not math.isfinite(duration) or duration<0:raise RuntimeError('Invalid action duration')
        discount=self.gamma**(duration/self.reference);potential,distance=self.potential(observation,info)
        task_success=False
        if self.task:
            rid=('%03d%02d%02d'%tuple(round(float(v)*1000) for v in observation['room'])) if observation['room_valid'][0] else None
            crossed=self.task.get('success_room') is not None and rid==self.task['success_room']
            arrived=(crossed and info.get('diagnostics',{}).get('control_blocked') is False
                if self.success_mode=='room_entry' else distance<=self.task['radius'] or crossed)
            task_success=arrived and not info.get('failure')
            if crossed:distance=0.
            if math.isfinite(distance):self.best_distance=distance if self.best_distance is None else min(self.best_distance,distance)
            if task_success:base=1.;term=True
            elif term:base=-1.
            elif self.steps>=self.task['horizon']:trunc=True;info=dict(info,truncation_reason='calibration_horizon')
        shaping=discount*(0. if term else potential)-self.previous
        navigation_cost=0.
        if self.task and self.navigation_reward in ('distance_cost_v1','distance_cost_potential_v2'):
            if self.navigation_reward=='distance_cost_v1':shaping=0.
            density=self.distance_density(distance)
            if observation['room_valid'][0] and rid not in (self.task['room'],self.task.get('success_room')):density=1.
            seconds=duration/self.reference
            integrated_seconds=seconds if self.gamma==1 else -math.expm1(seconds*math.log(self.gamma))/-math.log(self.gamma)
            navigation_cost=-self.cost_rate*integrated_seconds*(self.previous_density+density)/2
            self.previous_density=density
        unscaled_reward=discount*base+shaping+navigation_cost
        reward=self.reward_scale*unscaled_reward
        self.previous=potential
        return observation,reward,term,trunc,dict(info,transition_discount=discount,
            elapsed_reference_units=duration/self.reference,task_success=task_success,
            task_distance=distance if distance is not None and math.isfinite(distance) else None,
            task_best_distance=self.best_distance,
            reward_terms=dict(base=base,discounted_base=discount*base,potential_shaping=shaping,navigation_cost=navigation_cost,
                              reward_scale=self.reward_scale,unscaled_reward=unscaled_reward),
            learning_objective=self.config)

    def synchronize(self):return self.process(*self.env.synchronize(),count_step=False)
