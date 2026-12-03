import copy
import json
from pathlib import Path
import tempfile
import unittest
from tools.summarize_speed_matrix import summarize


def profile(speed):
    steps=[dict(action=action,heading_delta_radians=.48 if action==2 else -.48,phases=[
        dict(input_applied=True,native_input_timer=True,input_hold_ui_ticks=8,updates=4)])
        for action in (2,3)*16]
    return dict(requested_speed=speed,status='complete',steps=steps,
        isolated_pulses=[dict(action=1,settled_distance=97,immediate_distance=95) for _ in range(2)],
        resets=[dict(health=2000) for _ in range(3)],
        free_running=[dict(simulated_seconds_per_wall_second=speed)],
        closed_loop=dict(correct_turn_direction=32,turn_attempts=32,forward_moves=14,decisions_per_second=3))


class SpeedMatrixTests(unittest.TestCase):
    def test_wall_budgets_scale_slow_motion_without_changing_config(self):
        from tools.cleanrl_env import private_wall_time_scale,wall_time_options
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'PCSX2.ini'
            config=dict(input_backend='local_shared',input_guard=dict(settings_file=str(path)),env=dict(step_timeout=5,result_timeout=120))
            for scalar,expected in ((.05,20),(.5,2),(1,1),(1.5,1),(10,1)):
                with self.subTest(scalar=scalar):
                    path.write_text(f'[Framerate]\nNominalScalar={scalar}\n')
                    scale=private_wall_time_scale(config);self.assertEqual(scale,expected)
                    options=wall_time_options(config,scale)
                    self.assertEqual(options['step_timeout'],5*expected)
                    self.assertEqual(options['transition_timeout'],30*expected)
                    self.assertEqual(config['env']['step_timeout'],5)
            for scalar in (0,.01,11,float('nan')):
                path.write_text(f'[Framerate]\nNominalScalar={scalar}\n')
                with self.subTest(invalid=scalar),self.assertRaises(ValueError):private_wall_time_scale(config)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.raw=dict(profiles=[profile(1),profile(4)])
        for speed in (1,4):
            directory=self.root/f'route_{speed}x';directory.mkdir()
            (directory/'result.json').write_text(json.dumps(dict(status='complete',read_exit_verified=True,
                recovery_verified=True,gate_verified=True,gate_control_recovered=True,
                source_unchanged=dict(source_save=True,source_settings=True))))

    def test_reports_mixed_sequence_blocks_without_calling_isolated_motion_failure(self):
        report=summarize(self.raw,self.root)
        self.assertEqual(report['passing_profiles'],2)
        self.assertEqual(report['profiles'][1]['mixed_sequence_forward_moves'],14)

    def test_rejects_large_effect_drift_or_missing_native_evidence(self):
        for fault in ('turn','forward','timer'):
            raw=copy.deepcopy(self.raw);case=raw['profiles'][1]
            if fault=='turn':
                for step in case['steps']:step['heading_delta_radians']*=1.2
            elif fault=='forward':
                for pulse in case['isolated_pulses']:pulse['settled_distance']*=1.2
            else:case['steps'][0]['phases'][0]['native_input_timer']=False
            with self.subTest(fault=fault):self.assertFalse(summarize(raw,self.root)['profiles'][1]['checks_passed'])

    def test_missing_route_cannot_pass(self):
        (self.root/'route_4x/result.json').unlink()
        self.assertFalse(summarize(self.raw,self.root)['profiles'][1]['checks_passed'])

    def test_corrected_route_retains_failed_initial_evidence(self):
        initial=self.root/'route_4x/result.json';successful=json.loads(initial.read_text())
        initial.write_text(json.dumps(dict(status='failed',error='Outside interaction range')))
        corrected=self.root/'corrected';corrected.mkdir();successful['requested_speed']=4
        (corrected/'result.json').write_text(json.dumps(successful))
        result=summarize(self.raw,self.root,[corrected])['profiles'][1]
        self.assertTrue(result['checks_passed'])
        self.assertEqual(result['initial_route']['status'],'failed')


if __name__=='__main__':unittest.main()
