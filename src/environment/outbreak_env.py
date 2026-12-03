"""Gymnasium environment with an injectable emulator backend.

The policy receives mined memory values, not inferred enemy behavior labels.
Live control is asynchronous: elapsed counter units are reported explicitly.
"""
from dataclasses import dataclass
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np


@dataclass
class Snapshot:
    observation: dict
    tick: float
    success: bool = False
    failure: bool = False
    score: int = 0
    score_ready: bool = False
    diagnostics: dict | None = None


class OutbreakEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, backend, *, updates_per_action=4, max_steps=10000,
                 step_timeout=5.0, result_timeout=30.0, poll_interval=0.002,
                 score_scale=1.0, reward_mode='game_score', transition_timeout=30.0):
        super().__init__()
        if (not isinstance(updates_per_action, int) or updates_per_action < 1
                or not isinstance(max_steps, int) or max_steps < 1):
            raise ValueError("Positive integer action duration and horizon required")
        if (not np.isfinite([step_timeout, result_timeout, poll_interval, score_scale]).all()
                or min(step_timeout, result_timeout) <= 0 or poll_interval < 0):
            raise ValueError("Invalid timing/reward configuration")
        self.backend = backend
        self.updates_per_action = updates_per_action
        self.max_steps = max_steps
        self.step_timeout = step_timeout
        self.result_timeout = result_timeout
        self.poll_interval = poll_interval
        self.score_scale = score_scale
        if reward_mode not in ('game_score','zero','outcome'):raise ValueError('Unknown reward mode')
        if not np.isfinite(transition_timeout) or transition_timeout<=0:raise ValueError('Invalid transition timeout')
        self.reward_mode=reward_mode
        self.transition_timeout=transition_timeout

        self.action_space = getattr(backend,'action_space',spaces.MultiDiscrete([5] + [2] * 8))
        self.observation_space = spaces.Dict({
            name: spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
            for name, shape in backend.observation_shapes.items()
        })
        self._last = None
        self._needs_reset = True
        self._closed = False
        self._steps = 0

    def _validate(self, snapshot):
        if snapshot.success and snapshot.failure:
            raise RuntimeError("Conflicting success/failure flags")
        if not np.isfinite(snapshot.tick):
            raise RuntimeError("Non-finite game counter")
        if not self.observation_space.contains(snapshot.observation):
            raise RuntimeError("Observation does not match the configured memory layout")
        if not all(np.isfinite(v).all() for v in snapshot.observation.values()):
            raise RuntimeError("Non-finite observation; possible unloaded/reused record")
        return snapshot

    @staticmethod
    def _control_waiting(snapshot):
        diagnostics=snapshot.diagnostics or {}
        return 'control_blocked' in diagnostics and diagnostics['control_blocked'] is not False

    @staticmethod
    def _observation(snapshot):
        return {name: value.copy() for name, value in snapshot.observation.items()}

    def _info(self, snapshot):
        return {
            "game_counter": snapshot.tick,
            "success": snapshot.success,
            "failure": snapshot.failure,
            "result_score": snapshot.score,
            "score_ready": snapshot.score_ready,
            "diagnostics": dict(snapshot.diagnostics or {}),
        }

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("Environment is closed")
        super().reset(seed=seed)
        if options:
            raise ValueError("Reset options are not supported; configure the save-state backend")
        self._needs_reset = True
        if getattr(self.backend,'native_boundary',False):
            if not self.backend.controller.boundary:self.backend.controller.set_boundary(True)
            if not self.backend.config['reset'].get('verify_clock_reload'):raise ValueError('Native boundary requires verified queued save loading')
        self.backend.release()
        try:
            snapshot = self._validate(self.backend.reset())
            if getattr(self.backend,'native_boundary',False):
                self.backend.controller.set_boundary(True)
                proof=(snapshot.diagnostics or {}).get('reset_reload')
                snapshot=self._validate(self.backend.read())
                if proof:snapshot.diagnostics=dict(snapshot.diagnostics or {},reset_reload=proof)
            if snapshot.success or snapshot.failure or snapshot.score_ready:
                raise RuntimeError("Reset state already has outcome/results flags set")
            self._last = snapshot
            self._steps = 0
            self._needs_reset = False
            info = self._info(snapshot)
            info["seed_controls_emulator_rng"] = False
            return self._observation(snapshot), info
        finally:
            self.backend.release()

    def step(self, action, *, completion=None, control_completion=None):
        if self._closed or self._needs_reset:
            raise RuntimeError("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError("Action does not match the configured action space")
        if completion is not None and not callable(completion):raise ValueError('Completion predicate must be callable')
        start_tick = self._last.tick
        deadline = time.monotonic() + self.step_timeout
        snapshot = self._last
        timed_out = False
        previous_tick = start_tick
        start_ui=(snapshot.diagnostics or {}).get('ui_tick')
        ui_elapsed=0
        using_ui_clock=False
        duration_reached_tick=None
        hold_start_tick=start_tick;hold_start_ui=start_ui;input_applied=False;hold_ui=0
        input_release_tick=None;input_release_ui=None;fast_timing=False
        consumer_packet=None;consumer_finished=False;input_interruption=None;continuing_completion=False;publication_misses=0
        def update_ui_clock(current):
            nonlocal using_ui_clock,ui_elapsed
            d=current.diagnostics or {};ui=d.get('ui',{})
            using_ui_clock=using_ui_clock or (ui.get('valid') is True and ui.get('kind')==4)
            if using_ui_clock:
                value=d.get('ui_tick')
                if not isinstance(start_ui,int) or not isinstance(value,int):
                    raise RuntimeError('Pause UI needs a valid UI counter')
                delta=(value-start_ui)&0xffffffff
                if delta>0x10000000:raise RuntimeError('UI counter went backwards during step')
                ui_elapsed=delta
        try:
            prepared=getattr(self.backend,'take_prepared',lambda *_:None)(action,self.updates_per_action)
            if prepared is not None:
                timing=prepared['timing'];hold_start_tick=timing['start_game'];hold_start_ui=timing['start_ui']
                input_release_tick=timing['end_game'];input_release_ui=timing['end_ui'];previous_tick=input_release_tick
                using_ui_clock=input_applied=fast_timing=consumer_finished=True;consumer_packet=-1
                publication_misses=timing.get('publication_misses',0)
                snapshot=self._validate(self.backend.prepared_snapshot(prepared['values'],prepared['guard'],prepared['final']))
                update_ui_clock(snapshot)
            else:
                update_ui_clock(snapshot)
                dtype=np.float32 if isinstance(self.action_space,spaces.Box) else np.int64
                if not self._control_waiting(snapshot):
                    if (completion is None or getattr(self.backend,'native_boundary',False)) and getattr(self.backend,'consumer_timing',False):
                        consumer_packet=self.backend.apply_timed(np.asarray(action,dtype=dtype),self.updates_per_action,using_ui_clock)
                    else:self.backend.apply(np.asarray(action,dtype=dtype))
                    input_applied=True
                    if hasattr(self.backend,'input_clock'):
                        clock=self.backend.input_clock();hold_start_tick=float(clock['tick']);hold_start_ui=clock.get('ui_tick')
                        if not np.isfinite(hold_start_tick) or hold_start_tick<start_tick:raise RuntimeError(f'Invalid input publication clock: snapshot={start_tick}, publication={hold_start_tick}, ui_snapshot={start_ui}, ui_publication={hold_start_ui}')
                else:self.backend.release()
                while True:
                    if consumer_packet is not None and not consumer_finished:
                        timing=self.backend.input_timing(consumer_packet)
                        clock=self.backend.input_clock()
                        tick=float(clock['tick'])
                        if not np.isfinite(tick) or tick<previous_tick:raise RuntimeError('Native input observation clock regressed')
                        previous_tick=tick
                        if timing is not None:
                            publication_misses=timing.get('publication_misses',0)
                            if timing['status']&4:raise RuntimeError('Native input timer rejected its clock or heartbeat')
                            if not continuing_completion:hold_start_tick=timing['start_game'];hold_start_ui=timing['start_ui']
                            using_ui_clock=bool(timing['status']&8)
                            if timing['status']&2:
                                if getattr(self.backend,'native_boundary',False) and not timing['status']&16:raise RuntimeError('Native completion did not close its input boundary')
                                consumer_finished=True;fast_timing=True
                                input_release_tick=timing['end_game'];input_release_ui=timing['end_ui']
                                self.backend.release()
                        interrupt=(clock.get('control_blocked') is not False or clock.get('outcome_candidate')) and not getattr(self.backend,'native_boundary',False)
                        if not consumer_finished and not interrupt and time.monotonic()<deadline:
                            time.sleep(self.poll_interval);continue
                    elif input_applied and completion is None and hasattr(self.backend,'input_clock'):
                        clock=self.backend.input_clock()
                        if clock.get('fast_input_clock'):
                            fast_timing=True;tick=float(clock['tick'])
                            if not np.isfinite(tick) or tick<previous_tick:raise RuntimeError(f'Input clock regressed: previous={previous_tick}, current={tick}, ui={clock.get("ui_tick")}')
                            previous_tick=tick
                            using_ui_clock=using_ui_clock or bool(clock.get('paused_ui'))
                            ui_hold=(clock['ui_tick']-hold_start_ui)&0xffffffff if using_ui_clock and isinstance(hold_start_ui,int) else 0
                            if using_ui_clock and (not isinstance(hold_start_ui,int) or ui_hold>0x10000000):raise RuntimeError('Invalid fast input UI clock')
                            ready=ui_hold>=2*self.updates_per_action if using_ui_clock else tick-hold_start_tick>=self.updates_per_action
                            interrupt=clock.get('control_blocked') is not False or clock.get('outcome_candidate')
                            if not ready and not interrupt and time.monotonic()<deadline:
                                time.sleep(self.poll_interval);continue
                            if ready:
                                self.backend.release();input_release_tick=tick;input_release_ui=clock.get('ui_tick')
                    snapshot = self._validate(self.backend.read())
                    if snapshot.tick < previous_tick:
                        raise RuntimeError("Game counter went backwards; reset/load occurred during step")
                    previous_tick = snapshot.tick
                    update_ui_clock(snapshot)
                    if consumer_packet is not None and not consumer_finished and hasattr(self.backend,'input_interruption'):
                        input_interruption=self.backend.input_interruption(consumer_packet)
                        if input_interruption is not None:
                            released=float(input_interruption['tick']);released_ui=input_interruption['ui_tick']
                            if not np.isfinite(released) or not hold_start_tick<=released<=snapshot.tick:
                                raise RuntimeError('Invalid backend input interruption clock')
                            if not isinstance(released_ui,int) or not isinstance(hold_start_ui,int) or (released_ui-hold_start_ui)&0xffffffff>0x10000000:
                                raise RuntimeError('Invalid backend input interruption UI clock')
                            input_release_tick=released;input_release_ui=released_ui
                            break
                    hold_ui=((snapshot.diagnostics or {}).get('ui_tick',0)-hold_start_ui)&0xffffffff if using_ui_clock and isinstance(hold_start_ui,int) else 0
                    if using_ui_clock and (not isinstance(hold_start_ui,int) or hold_ui>0x10000000):raise RuntimeError('Invalid input publication UI clock')
                    if snapshot.success or snapshot.failure:
                        break
                    if self._control_waiting(snapshot):
                        break
                    duration_reached=consumer_finished if consumer_packet is not None else (hold_ui >= 2*self.updates_per_action if using_ui_clock else
                            snapshot.tick - hold_start_tick >= self.updates_per_action)
                    if duration_reached:
                        if duration_reached_tick is None:duration_reached_tick=snapshot.tick
                        if completion is None or completion(snapshot):break
                        if getattr(self.backend,'native_boundary',False) and time.monotonic()<deadline:
                            consumer_packet=self.backend.apply_timed(np.asarray(action,dtype=dtype),1,using_ui_clock)
                            consumer_finished=False;continuing_completion=True
                            continue
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    time.sleep(self.poll_interval)
        except BaseException:
            self._needs_reset = True
            raise
        finally:

            self.backend.release()

        elapsed = snapshot.tick - start_tick
        completion_wait=max(0.,snapshot.tick-duration_reached_tick) if completion is not None and duration_reached_tick is not None else 0.
        gated_updates=0
        def extra_control_wait(state):return bool(control_completion is not None and control_completion(state))
        if not (snapshot.success or snapshot.failure) and (self._control_waiting(snapshot) or extra_control_wait(snapshot)):
            gate_start=snapshot.tick
            gate_deadline=time.monotonic()+self.transition_timeout
            while ((snapshot.diagnostics or {}).get('control_blocked') is not False or extra_control_wait(snapshot)) and not (snapshot.success or snapshot.failure):
                if time.monotonic()>=gate_deadline:
                    timed_out=True
                    break
                time.sleep(self.poll_interval)
                if getattr(self.backend,'native_boundary',False):self.backend.boundary_advance(timeout=max(.001,gate_deadline-time.monotonic()))
                previous=snapshot.tick
                try:
                    snapshot=self._validate(self.backend.read())
                    if snapshot.tick<previous:raise RuntimeError('Game counter went backwards during door traversal')
                except BaseException:
                    self._needs_reset=True
                    raise
            gated_updates=snapshot.tick-gate_start
        success, failure = snapshot.success, snapshot.failure
        terminated = success or failure
        self._steps += 1
        truncated = timed_out or (self._steps >= self.max_steps and not terminated)
        reward = 0.0
        if terminated and self.reward_mode=='outcome':reward=1.0 if success else -1.0
        if terminated and self.reward_mode=='game_score':

            self._needs_reset = True
            deadline = time.monotonic() + self.result_timeout
            while not snapshot.score_ready:
                if time.monotonic() >= deadline:
                    error=RuntimeError("Outcome detected but result score never became ready; reward withheld")
                    error.transition_info=self._info(snapshot)
                    raise error
                time.sleep(self.poll_interval)
                if getattr(self.backend,'native_boundary',False):self.backend.boundary_advance(timeout=max(.001,deadline-time.monotonic()))
                snapshot = self._validate(self.backend.read())
            reward = float(snapshot.score) * self.score_scale
        self._last = snapshot
        self._needs_reset = terminated or truncated
        info = self._info(snapshot)
        info.update(success=success, failure=failure, elapsed_updates=elapsed,
                    requested_updates=self.updates_per_action,
                    action_overshoot=max(0.0, elapsed - self.updates_per_action),
                    traversal_wait_updates=gated_updates, total_elapsed_updates=snapshot.tick-start_tick,
                    exact_frame_stepping=False,native_poll_boundary=bool(getattr(self.backend,'native_boundary',False)),episode_steps=self._steps)
        info.update(input_clock='ui_counter' if using_ui_clock else 'game_counter',
                    input_applied=input_applied,input_start_tick=hold_start_tick,
                    pre_input_elapsed_updates=hold_start_tick-start_tick,
                    input_hold_updates=max(0.,(input_release_tick if input_release_tick is not None else previous_tick)-hold_start_tick) if input_applied else 0.,
                    input_release_tick=input_release_tick,fast_input_timing=fast_timing,
                    post_input_elapsed_updates=max(0.,snapshot.tick-input_release_tick) if input_release_tick is not None else None,
                    input_hold_ui_ticks=((input_release_ui-hold_start_ui)&0xffffffff if input_release_ui is not None else hold_ui) if using_ui_clock and input_applied else None,
                    input_duration_anchor='native_consumer_v1' if consumer_packet is not None else ('post_publish_v3' if hasattr(self.backend,'input_clock') else 'snapshot_legacy'),
                    native_input_timer=consumer_packet is not None,
                    input_publication_misses=publication_misses,
                    input_interrupted=input_interruption is not None,input_interruption=input_interruption,
                    ui_elapsed_ticks=ui_elapsed if using_ui_clock else None,
                    ui_requested_ticks=2*self.updates_per_action if using_ui_clock else None,
                    completion_required=completion is not None,
                    completion_wait_updates=completion_wait)
        if truncated:
            info["truncation_reason"] = ("completion_timeout" if completion is not None and duration_reached_tick is not None else
                                         "counter_timeout") if timed_out else "step_limit"
        return self._observation(snapshot), reward, terminated, truncated, info

    def close(self):
        if not self._closed:
            self._closed = True
            self._needs_reset = True
            try:
                self.backend.release()
            finally:
                self.backend.close()

    def synchronize(self):
        """Refresh after a neutral optimizer gap without attributing it to an action."""
        if self._closed or self._needs_reset:raise RuntimeError('Call reset before synchronization')
        self.backend.release();start=self._last.tick;previous=start;deadline=time.monotonic()+self.transition_timeout
        active=False;truncated=False
        try:
            while True:
                snapshot=self._validate(self.backend.read())
                if snapshot.tick<previous:raise RuntimeError('Game counter went backwards during synchronization')
                previous=snapshot.tick
                blocked=(snapshot.diagnostics or {}).get('control_blocked')
                active=active or self._control_waiting(snapshot)
                if snapshot.success or snapshot.failure or not active or blocked is False:break
                if time.monotonic()>=deadline:truncated=True;break
                time.sleep(self.poll_interval)
                if getattr(self.backend,'native_boundary',False):self.backend.boundary_advance()
            success,failure=snapshot.success,snapshot.failure;terminated=success or failure;reward=0.
            if terminated:
                self._needs_reset=True
                if self.reward_mode=='outcome':reward=1. if success else -1.
                if self.reward_mode=='game_score':
                    result_deadline=time.monotonic()+self.result_timeout
                    while not snapshot.score_ready:
                        if time.monotonic()>=result_deadline:raise RuntimeError('Neutral-gap result score never became ready; reward withheld')
                        time.sleep(self.poll_interval)
                        if getattr(self.backend,'native_boundary',False):self.backend.boundary_advance()
                        snapshot=self._validate(self.backend.read())
                    reward=float(snapshot.score)*self.score_scale
            self._last=snapshot;self._needs_reset=terminated or truncated
            info=self._info(snapshot);info.update(success=success,failure=failure,neutral_gap=True,
                elapsed_updates=snapshot.tick-start,total_elapsed_updates=snapshot.tick-start)
            if truncated:info['truncation_reason']='synchronization_timeout'
            return self._observation(snapshot),reward,terminated,truncated,info
        except BaseException:
            self._needs_reset=True;raise
        finally:self.backend.release()
