"""Bounded Type A tank-control input recipes, not guaranteed gameplay outcomes."""
import hashlib
import json
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces

SOURCES = (
    'https://www.videogamemanual.com/PS2/Resident%20Evil-%20Outbreak%20File%20%232%20%28USA%29.pdf',
    'https://gamefaqs.gamespot.com/ps2/920238-resident-evil-outbreak-file-2/faqs/36884',
)
BUTTONS = ('cross', 'square', 'circle', 'triangle', 'l1', 'r1', 'l2', 'r2')
DEFAULT_TIMING = dict(move=4, forward=4, ready=24, attack=3, tap=3, release=2, quick_turn=4, reload=4)
TAP_ACTIONS = {'interact_confirm_attempt', 'cancel_unready', 'inventory_toggle', 'reload_attempt'}
EXECUTION = dict(edge_neutral_updates=2, inventory_settle_updates=24,pickup_confirm_min_updates=6,
                 ready_completion_interrupt_categories=[3,4,5],
                 ready_completion_interrupt_actions=[[1,96]],ready_completion_zero_health=True,
                 inventory_waits_for_weapon_lowering=True,unchanged_inventory_is_noop=True,
                 submenu_settle_updates=12, busy_wait_timeout_seconds=5,
                 quick_turn_waits_for_idle=True,inventory_toggle_cancels_item_submenu=True,
                 ready_holds_until_action_2_1_phase_13=True,recheck_busy_after_release=True,
                 ready_idle_refusal_budget_updates=120,
                 inventory_toggle_verifies_context=True)
EXECUTION['inventory_submenu_refusal_is_bounded_noop']=True
EXECUTION.update(inventory_context_refresh_updates=4,inventory_context_refresh_attempts=6,
                 inventory_unknown_submenu_withholds_input=True)
EXECUTION['duration_anchor']='local_consumer_ui_ticks_v1_or_post_publish_v3'
EXECUTION['movement_completion']='neutral_min4_then_observed_idle_v2'
EXECUTION['backend_input_interruption']='return_observed_state_without_replaying_v1'
EXECUTION['wall_budget_policy']='configured_nominal_slowmotion_v1'


def recipes(timing=None):
    t = dict(DEFAULT_TIMING)
    if timing:
        if set(timing) - (set(t) | {'turn'}):
            raise ValueError('Unknown semantic timing key')
        t.update(timing)
    if not timing or 'forward' not in timing:t['forward']=t['move']
    t.setdefault('turn',t['move'])
    if any(not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 120 for v in t.values()):
        raise ValueError('Semantic durations must be 1..120 game-counter units')
    t['tap']=max(3,t['tap']);t['release']=max(2,t['release'])
    def phase(direction=0, buttons=(), duration='move', extra=()):
        return dict(action=[direction]+[int(b in buttons) for b in BUTTONS], updates=t[duration], extra=list(extra))
    rows = []
    def add(name, *phases):
        rows.append(dict(name=name, phases=list(phases)))
    add('wait', phase())
    for name, direction in (('walk_forward', 1), ('walk_backward', 2), ('turn_left', 3), ('turn_right', 4)):
        add(name, phase(direction, duration='turn' if name.startswith('turn_') else 'move'))
    for name, direction in (('run_forward', 1), ('run_curve_left', 5), ('run_curve_right', 6)):
        add(name, phase(direction, ('circle',), 'forward' if name=='run_forward' else 'move'))
    add('quick_turn', phase(2, ('circle',), 'quick_turn'), phase(duration='release'))
    add('interact_confirm_attempt', phase(buttons=('cross',), duration='tap'), phase(duration='release'))
    add('cancel_unready', phase(buttons=('circle',), duration='tap'), phase(duration='release'))
    add('weapon_ready_auto', phase(buttons=('r1',), duration='ready'))
    add('weapon_ready_forward', phase(buttons=('r2',), duration='ready'))
    add('attack_auto_attempt', phase(buttons=('r1',), duration='ready'),
        phase(buttons=('r1', 'cross'), duration='attack'), phase(buttons=('r1',), duration='release'))
    add('attack_forward_attempt', phase(buttons=('r2',), duration='ready'),
        phase(buttons=('r2', 'cross'), duration='attack'), phase(buttons=('r2',), duration='release'))
    add('special_action_attempt', phase(buttons=('r1',), duration='ready'),
        phase(buttons=('r1', 'circle'), duration='attack'), phase(duration='release'))
    add('reload_attempt', phase(buttons=('l1',), duration='reload'), phase(duration='release'))
    add('switch_auto_target_attempt', phase(buttons=('r1',), duration='ready'),
        phase(buttons=('r1', 'l1'), duration='tap'), phase(buttons=('r1',), duration='release'))
    for name, direction in (('aim_up', 1), ('aim_down', 2), ('aim_turn_left', 3), ('aim_turn_right', 4)):
        add(name, phase(buttons=('r2',), duration='ready'), phase(direction, ('r2',)))
    for name, direction in (('ready_walk_forward', 1), ('ready_walk_backward', 2)):
        add(name, phase(buttons=('r1',), duration='ready'), phase(direction, ('r1', 'l1')))
    add('inventory_toggle', phase(duration='tap', extra=('START',)), phase(duration='release'))
    return rows


ACTION_COUNT = len(recipes())


def catalog(timing=None):
    rows = recipes(timing)
    payload = dict(version='outbreak.semantic.type_a.v2', control_mode='tank', control_type='A',
                   timing_verified=False, actions=rows, execution=dict(EXECUTION))
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


class SemanticActionEnv(gym.Wrapper):
    def __init__(self, env, timing=None, stop_requested=None, max_seconds=10, wall_time_scale=1):
        super().__init__(env)
        if not isinstance(env.action_space, spaces.MultiDiscrete) or list(env.action_space.nvec) != [9]+[2]*8:
            raise ValueError('Semantic recipes require Type A tank controls')
        self.catalog = catalog(timing)
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.stop_requested = stop_requested or (lambda: False)
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError('Positive macro timeout required')
        if not np.isfinite(wall_time_scale) or not 1<=wall_time_scale<=20:raise ValueError('Wall-time scale must be 1..20')
        self.wall_time_scale=wall_time_scale;self.max_seconds = max_seconds*wall_time_scale

    @property
    def backend(self):
        return self.env.backend

    @property
    def updates_per_action(self):
        return self.env.updates_per_action

    def synchronize(self):
        return self.env.synchronize()

    def _diagnostics(self):
        snapshot=getattr(self.env.unwrapped,'_last',None)
        return (snapshot.diagnostics or {}) if snapshot is not None else {}

    def _busy(self, inventory=False):
        d=self._diagnostics()
        if 'player_action' not in d:return False
        if 'ui' in d and d['ui'].get('valid') is not True:return True
        if d.get('ui',{}).get('active') is True:return False
        if not d.get('player_action_valid',False):return True
        c,a,p=d['player_action']
        if inventory and c==2:return True
        return (c==1 and (a in (21,47,56) or a==0 and p in (1,10)) or
                c==2 and a in (0,3,7,9,18,35))

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError('Invalid semantic action ID')
        row = self.catalog['actions'][int(action)]
        original = self.env.updates_per_action
        elapsed = reward = 0.
        phases = []
        started = time.monotonic()
        obs = info = None
        term = trunc = False
        def run(phase, reason='recipe', control_completion=None):
            nonlocal obs,info,term,trunc,reward,elapsed
            if self.stop_requested():raise KeyboardInterrupt()
            if time.monotonic()-started>=self.max_seconds:raise TimeoutError('Semantic action exceeded wall-time limit')
            if phase['extra']:
                if not hasattr(self.backend,'set_extra_buttons'):raise RuntimeError('Backend cannot send extra buttons')
                self.backend.set_extra_buttons(phase['extra'])
            self.env.updates_per_action=phase['updates']
            action=phase['action']
            ready=reason=='recipe' and action[0]==0 and sum(action[1:])==1 and (action[6] or action[8])
            phase_tick=getattr(getattr(self.env.unwrapped,'_last',None),'tick',None)
            idle_refusal=False
            def prepared(snapshot):
                nonlocal idle_refusal
                d=snapshot.diagnostics or {}
                if 'player_action' not in d or d.get('ui',{}).get('active') is True:return True
                if d.get('player_action_valid') is True and d['player_action'][0] in EXECUTION['ready_completion_interrupt_categories']:return True
                if d.get('player_action_valid') is True and (d['player_action'][:2] in EXECUTION['ready_completion_interrupt_actions'] or d.get('player_health')==0):return True
                if (d.get('player_action_valid') is True and d['player_action']==[1,0,11]
                        and phase_tick is not None and snapshot.tick-phase_tick>=EXECUTION['ready_idle_refusal_budget_updates']):
                    idle_refusal=True;return True
                return d.get('player_action_valid') is True and d['player_action']==[2,1,13]
            options=dict(completion=prepared) if ready and 'player_action' in self._diagnostics() else {}
            if control_completion is not None:options['control_completion']=control_completion
            obs,r,term,trunc,info=self.env.step(np.asarray(action,np.int64),**options)
            reward+=r;elapsed+=info.get('total_elapsed_updates',info.get('elapsed_updates',phase['updates']))
            phases.append(dict(phase,reason=reason,elapsed_updates=info.get('total_elapsed_updates'),
                input_applied=info.get('input_applied'),input_start_tick=info.get('input_start_tick'),
                input_hold_updates=info.get('input_hold_updates'),pre_input_elapsed_updates=info.get('pre_input_elapsed_updates'),
                fast_input_timing=info.get('fast_input_timing'),input_release_tick=info.get('input_release_tick'),
                completion_wait_updates=info.get('completion_wait_updates',0),input_clock=info.get('input_clock'),
                input_hold_ui_ticks=info.get('input_hold_ui_ticks'),native_input_timer=info.get('native_input_timer'),
                input_duration_anchor=info.get('input_duration_anchor'),input_publication_misses=info.get('input_publication_misses'),input_interrupted=info.get('input_interrupted'),
                input_interruption=info.get('input_interruption')))
            if idle_refusal:info=dict(info,ready_attempt_result='idle_after_bounded_ready_attempt')
            return term or trunc or idle_refusal or bool(info.get('traversal_wait_updates',0)) or info.get('input_interrupted',False)
        def neutral(updates,reason):
            return run(dict(action=[0]*9,updates=updates,extra=[]),reason)
        def settle_busy():
            deadline=time.monotonic()+EXECUTION['busy_wait_timeout_seconds']*self.wall_time_scale
            def loading_pose():
                snapshot=getattr(self.env.unwrapped,'_last',None)
                values=getattr(snapshot,'observation',{});player=values.get('player');valid=values.get('player_valid')
                if player is None or valid is None or len(player)<6 or len(valid)<6 or not all(valid[i]==1 for i in (0,1,2,5)):return None
                pose=tuple(float(player[i]) for i in (0,1,2,5))
                return pose if np.isfinite(pose).all() else None
            def idle_gate_loading(d):
                door=d.get('door_interaction',{});gate=d.get('notebook_gate',{})
                return (d.get('room')==3 and d.get('player_action_valid') is True and d.get('player_action')==[1,0,10] and
                    d.get('ui',{}).get('valid') is True and d['ui'].get('active') is False and
                    gate.get('valid') is True and gate.get('gate_solved') is True and
                    door.get('coherent') is True and door.get('variant')==2 and door.get('mode')==1)
            gate_pose=None;stationary_gate_samples=0
            while self._busy(inventory=row['name']=='inventory_toggle'):
                if time.monotonic()>=deadline:
                    if stationary_gate_samples>=30 and row['name']=='interact_confirm_attempt':
                        def still_loading(snapshot):
                            d=snapshot.diagnostics or {}
                            return not (d.get('room')==4 and d.get('player_action_valid') is True and
                                d.get('ui',{}).get('valid') is True and d['ui'].get('active') is False)
                        run(dict(action=[0]*9,updates=1,extra=[]),'zoo_gate_idle_loading_wait',control_completion=still_loading)
                        info['zoo_gate_idle_loading_wait']=True
                        return True
                    raise TimeoutError('Recognized player animation did not settle; tap withheld')
                if neutral(2,'animation_settle'):return True
                current_pose=loading_pose()
                if current_pose is not None and idle_gate_loading(self._diagnostics()):
                    stationary_gate_samples=stationary_gate_samples+1 if current_pose==gate_pose else 0
                    gate_pose=current_pose
                else:
                    gate_pose=None;stationary_gate_samples=0
            return False
        try:
            movement={'walk_forward','walk_backward','turn_left','turn_right','run_forward','run_curve_left','run_curve_right'}
            diagnostics=self._diagnostics()
            if (getattr(self.backend,'config',{}).get('native_batch') and row['name'] in movement|{'wait'} and len(row['phases'])==1
                    and diagnostics.get('control_blocked') is False and diagnostics.get('ui',{}).get('valid') is True
                    and diagnostics['ui'].get('active') is False and diagnostics.get('player_action_valid') is True
                    and diagnostics.get('notebook_gate',{}).get('gate_solved') is not True
                    and self.env._steps+2<=self.env.max_steps):
                plan=list(row['phases'])
                if row['name'] in movement:plan.append(dict(action=[0]*9,updates=4,extra=[]))
                try:self.backend.prepare_batch(plan,min(self.env.step_timeout,self.max_seconds-(time.monotonic()-started)))
                except BaseException:self.env._needs_reset=True;raise
            skipped=False
            ui=self._diagnostics().get('ui',{})
            if row['name']=='inventory_toggle' and ui.get('kind')==1 and ui.get('valid'):
                if ui.get('submenu') is None:
                    for _ in range(EXECUTION['inventory_context_refresh_attempts']):
                        skipped=neutral(EXECUTION['inventory_context_refresh_updates'],'inventory_context_refresh')
                        if skipped:break
                        ui=self._diagnostics().get('ui',{})
                        if not (ui.get('valid') is True and ui.get('kind')==1 and ui.get('submenu') is None):break
                    if not skipped:
                        if ui.get('valid') is not True:raise RuntimeError('Inventory context invalid after neutral refresh; toggle withheld')
                        if ui.get('kind')==1 and ui.get('submenu') is None:
                            info=dict(info,inventory_toggle_result='submenu_unresolved_input_withheld',inventory_transition_observed=False)
                            skipped=True
                        elif ui.get('kind')==0:
                            info=dict(info,inventory_toggle_result='inventory_closed_during_refresh',inventory_transition_observed=True)
                            skipped=True
                        elif ui.get('kind')!=1:raise RuntimeError('Inventory context changed to another UI; toggle withheld')
                if not skipped and ui['submenu']:
                    skipped=neutral(EXECUTION['edge_neutral_updates'],'submenu_edge')
                    if not skipped:
                        skipped=run(dict(action=[0,0,0,1,0,0,0,0,0],updates=3,extra=[]),'close_item_submenu')
                    if not skipped:skipped=neutral(EXECUTION['submenu_settle_updates'],'submenu_close_settle')
                    if not skipped:
                        after=self._diagnostics().get('ui',{})
                        if after.get('valid') is True and after.get('kind')==1 and after.get('submenu') is True:
                            info=dict(info,inventory_toggle_result='submenu_close_refused',inventory_transition_observed=False)
                            skipped=True
                        elif after.get('valid') is True and after.get('kind')==0:
                            info=dict(info,inventory_toggle_result='cancel_closed_inventory',inventory_transition_observed=True)
                            skipped=True
                        elif after.get('valid') is True and after.get('kind')==1 and after.get('submenu') is False:pass
                        else:raise RuntimeError('Inventory context became unknown after cancel; Start withheld')
            if row['name'] in TAP_ACTIONS:
                skipped=skipped or settle_busy() or neutral(EXECUTION['edge_neutral_updates'],'button_edge') or settle_busy()
            if not skipped:
                for phase in row['phases']:
                    if (row['name']=='interact_confirm_attempt' and phase['action'][1] and
                            self._diagnostics().get('ui',{}).get('name')=='pickup_prompt'):
                        phase=dict(phase,updates=max(phase['updates'],EXECUTION['pickup_confirm_min_updates']))
                    if run(phase):break
            if not (term or trunc or info.get('traversal_wait_updates',0) or info.get('inventory_toggle_result') or info.get('input_interrupted')):
                if row['name'] in ('quick_turn','reload_attempt'):settle_busy()
                elif row['name']=='inventory_toggle':
                    if not neutral(EXECUTION['inventory_settle_updates'],'inventory_settle'):
                        settle_busy()
                        if not (term or trunc) and ui.get('valid') and ui.get('kind') in (0,1):
                            after=self._diagnostics().get('ui',{})
                            if after.get('valid') is not True:
                                raise RuntimeError('Inventory toggle ended with invalid UI context')
                            info=dict(info,inventory_transition_observed=after.get('kind')==1-ui['kind'])
                elif row['name'] in TAP_ACTIONS and self._diagnostics().get('ui',{}).get('active') is True:
                    neutral(EXECUTION['submenu_settle_updates'],'ui_settle')
                elif row['name'] in ('walk_forward','walk_backward','turn_left','turn_right','run_forward','run_curve_left','run_curve_right'):
                    settle_started=elapsed;settle_deadline=time.monotonic()+EXECUTION['busy_wait_timeout_seconds']*self.wall_time_scale
                    neutral(4,'movement_release_settle')
                    def pose():
                        snapshot=getattr(self.env.unwrapped,'_last',None)
                        values=getattr(snapshot,'observation',{});player=values.get('player');valid=values.get('player_valid')
                        if player is None or valid is None or len(player)<6 or len(valid)<6 or not all(valid[i]==1 for i in (0,1,2,5)):return None
                        result=tuple(float(player[i]) for i in (0,1,2,5))
                        return result if np.isfinite(result).all() else None
                    released_pose=pose();stationary=released_pose is not None
                    for _ in range(30):
                        if term or trunc or info.get('traversal_wait_updates',0):break
                        d=self._diagnostics();motion=d.get('player_action',[])
                        if d.get('ui',{}).get('active') is True or d.get('control_blocked') is True:break
                        if d.get('player_action_valid') is not True or len(motion)!=3 or motion[0]!=1 or motion[1] not in (1,2,3,4,5,6):break
                        if time.monotonic()>settle_deadline:raise TimeoutError('Movement did not settle within bounded neutral wait')
                        if neutral(2,'movement_settle'):break
                        stationary=stationary and pose()==released_pose
                    else:
                        from tools.player_door_transition import zoo_gate_loading_candidate
                        d=self._diagnostics()
                        if not stationary or not zoo_gate_loading_candidate(d,d.get('notebook_gate',{})):
                            raise RuntimeError('Movement remained active after bounded neutral updates')
                        def still_loading(snapshot):
                            state=snapshot.diagnostics or {}
                            motion=state.get('player_action',[])
                            return (state.get('player_action_valid') is not True or state.get('ui',{}).get('valid') is not True or
                                len(motion)==3 and motion[0]==1 and motion[1] in (1,2,3,4,5,6) and motion[2]==2)
                        run(dict(action=[0]*9,updates=1,extra=[]),'zoo_gate_loading_wait',control_completion=still_loading)
                        info=dict(info,zoo_gate_loading_wait=True)
                    info=dict(info,movement_settle_updates=elapsed-settle_started)
            info = dict(info, semantic_action=int(action), semantic_name=row['name'], semantic_phases=phases,
                        total_elapsed_updates=elapsed, semantic_outcome_verified=False)
            return obs, reward, term, trunc, info
        except BaseException as exc:
            snapshot=getattr(self.env.unwrapped,'_last',None)
            context=info if info is not None else self.env._info(snapshot) if snapshot is not None and hasattr(self.env,'_info') else {}
            exc.transition_info=dict(context,semantic_action=int(action),semantic_name=row['name'],semantic_phases=phases,total_elapsed_updates=elapsed)
            raise
        finally:
            self.env.updates_per_action = original
            self.backend.release()
