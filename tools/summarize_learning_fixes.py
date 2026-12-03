"""Collect the bounded learning-fix verification results without model imports."""
import argparse
import json
from pathlib import Path


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('derived/verification/ppo_learning_audit_20261125/fixes_summary.json'))
    a=p.parse_args();base=Path('derived/verification/ppo_learning_audit_20261125');training=Path('derived/training/learning_fixes_20261125')
    trial=read(training/'calibration_cpu_v1/trial.json');initial=read(training/'initial_baseline/evaluation.json')
    tests=read(base/'fixes_tests_final.json');gate=read(base/'fixes_context_v1/gate.json')
    clock=read(base/'clock_v2/clock.json');sensitivity=read(base/'fixes_state_sensitivity.json')
    old=read(base/'offline.json')['weights']['observed_state_behavior'];smoke=read(training/'cuda_smoke_v2/summary.json')
    policies={}
    for arm in ('sparse','potential'):
        for method,values in trial['arms'][arm]['evaluation']['aggregate'].items():
            policies[arm+'_'+method]=dict(target_arrivals=values['task_successes'],episodes=values['episodes'],truncated=values['censored'])
    for method,values in initial['aggregate'].items():
        policies[method]=dict(target_arrivals=values['task_successes'],episodes=values['episodes'],truncated=values['censored'])
    result=dict(status='verified_scoped_learning_fixes',fully_gameplay_verified=False,
        implemented=['separate_map_live_state_and_pixel_encoders','static_map_once_dynamic_history','key_categorical_features',
            'bounded_potential_rewards','explicit_navigation_calibration','private_process_clock_with_watchdog',
            'elapsed_time_discount_and_gae','sample_argmax_random_and_initial_evaluation','legacy_checkpoint_rejection'],
        software={k:tests[k] for k in ('tests','failures','errors','skipped','success','cuda_execution_verified')},
        contextual_gate=dict(correct_probability=gate['mean_correct_probability'],argmax_accuracy=gate['argmax_accuracy'],saturation=gate['saturation'],passed=gate['passed']),
        clock=clock,calibration=dict(status=trial['status'],steps_per_arm=trial['protocol']['training_steps_per_arm'],policies=policies,
            limits='One training seed, fixed nearby target and spawn, five evaluation episodes per condition, 64 decision cap with variable-duration actions. No full-game success conclusion'),
        state_sensitivity=sensitivity,
        sensitivity_sd_ratio=sensitivity['max_action_probability_sd']/max(old['final_probability_std_across_states']),
        cuda=dict(smoke_status=smoke['status'],smoke_steps=smoke['steps_this_run'],sustained_verified=False,
            longer_run='Stopped at 801 decisions by physical-memory guard; CPU calibration completed fresh'),
        source_unchanged=trial['source_unchanged'],initial_baseline_source_unchanged=initial['source_unchanged'],
        remaining=['Natural full-scenario successful ending and semantic mapping of objective bits need live validation',
            'Broader rooms, characters, weapons and multi-seed learning are not established',
            'Live visual/hybrid capture was not exercised; software paths were tested',
            'Sustained CUDA needs sufficient host RAM; keep guards enabled'],
        references=dict(trial=str(training/'calibration_cpu_v1/trial.json'),initial=str(training/'initial_baseline/evaluation.json'),
            report='documentation/learning_fixes_20261125.txt'))
    optional=base/'offline_adapter_final.log'
    result['software']['isolated_optional_adapter_passed']=optional.exists() and optional.read_text().strip().endswith('OK')
    result['full_scenario_reward_default']='sparse outcome; event shaping requires verified objective whitelist'
    result['unidentified_event_observed']=dict(index=27,mask=134217728,meaning=None,automatically_rewarded=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],policies=policies,software=result['software'])))


if __name__=='__main__':main()
