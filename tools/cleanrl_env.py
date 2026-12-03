"""Construct the Outbreak/CleanRL boundary without policy or optimizer code."""
from src.environment.cleanrl_adapter import CleanRLActionEnv,CleanRLObservationEnv
from src.environment.semantic_actions import SemanticActionEnv
import math


def private_wall_time_scale(config):
    if config.get('input_backend')!='local_shared':return 1.
    from tools.prepare_training_instance import read_ini
    scalar=float(read_ini(config['input_guard']['settings_file'])['Framerate']['NominalScalar'])
    if not math.isfinite(scalar) or not .05<=scalar<=10:raise ValueError('Private nominal speed must be 0.05..10')
    return 1/min(1.,scalar)


def wall_time_options(config,scale):
    options=dict(config.get('env',{}))
    for name,default in (('step_timeout',5.),('transition_timeout',30.),('result_timeout',30.)):
        options[name]=options.get(name,default)*scale
    return options


def validate_config(config,action_set):
    if config.get('notebook_target_bearing') and not (config.get('notebook_gate') and config.get('pose_only') and (config.get('pickup_action_limit') or config.get('learning_objective',{}).get('task',{}).get('success_mode') in ('restaurant_exit','zoo_entry'))):
        raise ValueError('Target bearing requires pose-only notebook pickup, restaurant exit or zoo entry')
    if config.get('native_batch') and not config.get('lean_navigation'):raise ValueError('Native batches require the lean navigation sampler')
    if config.get('lean_navigation') and not (config.get('pose_only') and config.get('navigation_door_only') and config.get('navigation_setup') and config.get('input_boundary')=='native_poll_gate_v1' and action_set=='semantic'):
        raise ValueError('Lean sampler requires the guarded pose-only navigation preset')
    if config.get('input_boundary') not in (None,'native_poll_gate_v1'):raise ValueError('Unknown native input boundary')
    if config.get('input_boundary') and (config.get('input_backend')!='local_shared' or config.get('interaction_clock')!='private_process_boundary_v1'):
        raise ValueError('Native boundary requires the owned local-input clock contract')
    if config.get('schema') not in ('outbreak.telemetry.v2','outbreak.telemetry.v3'):raise ValueError('Telemetry V2/V3 config required')
    if config.get('controls_verified') is not True:raise ValueError('Verify virtual controller mapping before live input')
    if action_set=='semantic' and (config.get('action_mode','tank')!='tank' or config.get('control_type')!='A'):
        raise ValueError('Semantic recipes require verified US Type A tank controls')


def make_factory(config,*,synthetic=False,action_set='raw',observation_mode='state',history=4,game_window=None,
                 stop_requested=None,encoder='legacy'):
    if action_set not in ('raw','semantic'):raise ValueError('Unknown action set')
    if observation_mode not in ('state','visual','hybrid'):raise ValueError('Unknown observation mode')
    if config.get('navigation_door_only') and config.get('movement_only'):raise ValueError('Choose one restricted action preset')
    if config.get('navigation_door_only') and action_set!='semantic':raise ValueError('Navigation/door curriculum requires semantic actions')
    if config.get('navigation_feedback') and not (config.get('pose_only') and config.get('navigation_door_only')):
        raise ValueError('Navigation feedback requires pose-only navigation/door actions')
    if not synthetic:
        validate_config(config,action_set)
        if observation_mode!='state' and game_window is None:raise ValueError('Visual/hybrid live input requires --game-window HWND')
    def factory():
        env=None;capture=None;learning_spec=None
        try:
            wall_scale=1. if synthetic else private_wall_time_scale(config)
            if synthetic:
                from src.environment.synthetic import SyntheticEnv
                env=SyntheticEnv(config.get('action_mode','tank'),raw_menu_buttons=config.get('raw_menu_buttons',False),
                    exclude_raw_pause=config.get('exclude_raw_pause',False))
                description=env.description
                raw=env
                if observation_mode!='state':
                    import numpy as np
                    capture=lambda:np.full((1,48,64),min(raw.count,255),np.uint8)
            else:
                from src.environment.telemetry_backend import TelemetryBackend
                from src.environment.outbreak_env import OutbreakEnv
                if config.get('navigation_setup'):
                    if config.get('lean_navigation'):
                        from src.environment.lean_navigation import LeanNavigationBackend
                        backend=LeanNavigationBackend(config)
                    else:
                        from src.environment.navigation_setup import NavigationSetupBackend
                        backend=NavigationSetupBackend(config)
                else:backend=TelemetryBackend(config)
                try:env=OutbreakEnv(backend,**wall_time_options(config,wall_scale))
                except BaseException:backend.close();raise
                description=backend.encoder.description()
                if observation_mode!='state':
                    from src.environment.capture import PixelCapture
                    capture=PixelCapture(game_window)
            if action_set=='semantic':
                timing=dict(config.get('semantic_timing') or {})
                if config.get('navigation_door_only'):timing.setdefault('forward',12)
                env=SemanticActionEnv(env,timing,stop_requested=stop_requested,wall_time_scale=wall_scale)
            if config.get('movement_only'):
                if action_set!='semantic':raise ValueError('Movement curriculum requires semantic actions')
                from src.environment.navigation_curriculum import MovementOnlyActionEnv
                env=MovementOnlyActionEnv(env)
            if config.get('navigation_door_only'):
                if config.get('notebook_gate'):
                    from src.environment.navigation_prompt_actions import NavigationPromptActionEnv
                    env=NavigationPromptActionEnv(env,wall_time_scale=wall_scale)
                else:
                    from src.environment.navigation_door_actions import NavigationDoorActionEnv
                    env=NavigationDoorActionEnv(env)
            if config.get('learning_objective'):
                if config.get('notebook_gate'):
                    from src.environment.notebook_gate import NotebookGateObjective
                    env=NotebookGateObjective(env,config['learning_objective'])
                else:
                    from src.environment.learning_objective import LearningObjective
                    env=LearningObjective(env,config['learning_objective'])
                learning_spec=env.config
            env=CleanRLActionEnv(env)
            if config.get('pose_only'):
                if observation_mode!='state':raise ValueError('Pose-only curriculum requires state observations')
                from src.environment.navigation_curriculum import PoseOnlyObservationEnv
                env=PoseOnlyObservationEnv(env,description,history)
            else:env=CleanRLObservationEnv(env,description,observation_mode,history,capture,encoder)
            if config.get('navigation_feedback'):
                if config.get('notebook_gate'):
                    from src.environment.notebook_feedback import NotebookFeedbackEnv
                    env=NotebookFeedbackEnv(env)
                else:
                    from src.environment.navigation_feedback import NavigationFeedbackEnv
                    env=NavigationFeedbackEnv(env)
            if config.get('notebook_gate'):
                if config.get('pickup_action_limit'):
                    if config['learning_objective']['task'].get('success_mode')!='notebook_pickup':raise ValueError('Five-action pickup restriction requires the pickup goal')
                    from src.environment.notebook_pickup_actions import NotebookPickupActionEnv
                    env=NotebookPickupActionEnv(env)
                from src.environment.notebook_gate import NotebookTaskContext
                env=NotebookTaskContext(env)
                if config.get('notebook_target_bearing'):
                    from src.environment.notebook_bearing import NotebookBearingEnv
                    env=NotebookBearingEnv(env)
            if not synthetic:env.interface['action_execution']='native_poll_gate_v1' if config.get('input_boundary')=='native_poll_gate_v1' else 'local_consumer_ui_ticks_v2' if config.get('input_backend')=='local_shared' else 'post_publish_fast_release_v3'
            if not synthetic and config.get('reset',{}).get('verify_clock_reload'):env.interface['reset_protocol']='saved_ui_rollback_v1'
            if learning_spec:env.interface['learning_objective']=learning_spec
            if config.get('navigation_setup'):env.interface['navigation_setup']=dict(config['navigation_setup'])
            if config.get('interaction_clock')=='private_process_boundary_v1' and config.get('input_boundary')!='native_poll_gate_v1':
                from src.environment.process_clock import ProcessClock,FrozenBoundaryEnv
                env=FrozenBoundaryEnv(env,ProcessClock(config['owned_process']))
            elif config.get('input_boundary')=='native_poll_gate_v1':env.interface['interaction_clock']='native_poll_gate_v1'
            return env
        except BaseException:
            if env:env.close()
            if capture and hasattr(capture,'close'):capture.close()
            raise
    return factory
