import unittest
from src.environment.episode_signals import interpret,result_pointer,profile_verified,PROFILE


def result(failure=1,clear_flag=0):
    values={}
    for key,value in dict(failure=failure,clear_flag=clear_flag,results_pointer=0x8FF140,
                          program_pointer=0x8FF140,result_mode=1,stage=0).items():
        values['episode_'+key]=values['episode_'+key+'_start']=value
    values.update(episode_result_state=1,episode_result_state_guard=1,
        episode_results_pointer_guard=0x8FF140,episode_program_pointer_guard=0x8FF140,
        episode_failure_guard=failure,episode_clear_flag_guard=clear_flag,
        episode_result_mode_guard=1,episode_stage_guard=0)
    return values


class EpisodeSignalTests(unittest.TestCase):
    def test_viral_death_and_results_are_separate(self):
        values=result();values['episode_result_mode']=values['episode_result_mode_start']=0
        self.assertTrue(interpret(values)['failure'])
        self.assertFalse(interpret(values)['results_ready'])
        values=result()
        self.assertTrue(interpret(values)['failure']);self.assertTrue(interpret(values)['results_ready'])
        self.assertFalse(interpret(values)['success'])

    def test_clear_flag_ends_before_guarded_results_are_ready(self):
        values=result(0,1)
        self.assertTrue(interpret(values)['success'])
        for key,value in [('episode_result_mode',0),('episode_stage',2),
                          ('episode_program_pointer',0x900000),('episode_result_state',0),
                          ('episode_clear_flag_guard',0),('episode_result_state_guard',2)]:
            changed=dict(values);changed[key]=value
            self.assertFalse(interpret(changed)['results_ready'],key)
        values['episode_result_mode']=values['episode_result_mode_start']=0
        self.assertTrue(interpret(values)['success']);self.assertFalse(interpret(values)['results_ready'])

    def test_unknown_torn_or_invalid_values_fail_closed(self):
        self.assertFalse(any(interpret({})[k] for k in ('success','failure','results_ready')))
        for pointer in (0,-4,0x2000000,0x8FF141):
            values=result();values['episode_results_pointer']=values['episode_results_pointer_start']=pointer
            self.assertIsNone(result_pointer(values))
        values=result();values['episode_failure_start']=0
        self.assertFalse(interpret(values)['failure']);self.assertFalse(interpret(values)['results_ready'])
        values=result(1,1)
        self.assertTrue(interpret(values)['success']);self.assertTrue(interpret(values)['failure'])

    def test_verification_is_per_signal_and_named_profile(self):
        config={'episode_profile':dict(name=PROFILE,failure_verified=True,results_verified=True,success_verified=False)}
        self.assertTrue(profile_verified(config,'failure'));self.assertFalse(profile_verified(config,'success'))
        config['episode_profile']['name']='unknown'
        self.assertFalse(profile_verified(config,'failure'))

    def test_partial_profile_cannot_enable_task_reward_or_unverified_success(self):
        from unittest.mock import Mock
        from src.environment.telemetry_backend import TelemetryBackend
        profile=dict(name=PROFILE,failure_verified=True,results_verified=True,success_verified=False)
        with self.assertRaisesRegex(ValueError,'verified outcome'):
            TelemetryBackend(dict(episode_profile=profile,env={'reward_mode':'outcome'}))
        backend=TelemetryBackend.__new__(TelemetryBackend)
        backend.config={'episode_profile':profile};backend.player_pointer=0x4C5E10
        backend.encoder=Mock();backend.encoder.encode.return_value={}
        values=dict(result(),tick=10,tick_start=10,score=0,episode_result_score=25)
        snapshot=backend._snapshot(values)
        self.assertTrue(snapshot.failure);self.assertTrue(snapshot.score_ready);self.assertEqual(snapshot.score,25)
        self.assertFalse(snapshot.diagnostics['terminal_signals_verified'])
        values=dict(result(0,1),tick=10,tick_start=10,score=100)
        self.assertFalse(backend._snapshot(values).success)
