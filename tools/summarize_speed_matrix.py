"""Compare measured motion and complete-route evidence across speed settings."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean,median


def motion(case):
    steps=case.get('steps',[]);pulses=case.get('isolated_pulses',[])
    turns={str(action):mean(abs(s['heading_delta_radians']) for s in steps if s['action']==action)
        for action in (2,3)}
    forwards=[p for p in pulses if p['action']==1]
    phases=[p for s in steps for p in s['phases'] if p.get('input_applied')]
    native=[p for p in phases if p.get('native_input_timer') and isinstance(p.get('input_hold_ui_ticks'),(int,float))]
    return dict(turn_radians=turns,settled_forward=mean(p['settled_distance'] for p in forwards),
        turn_degrees_range=[min(abs(s['heading_delta_radians'])*180/math.pi for s in steps if s['action'] in (2,3)),
            max(abs(s['heading_delta_radians'])*180/math.pi for s in steps if s['action'] in (2,3))],
        settled_forward_range=[min(p['settled_distance'] for p in forwards),max(p['settled_distance'] for p in forwards)],
        isolated_forward_attempts=len(forwards),isolated_forward_moves=sum(p['settled_distance']>.5 for p in forwards),
        forward_observation_residual=max(abs(p['settled_distance']-p['immediate_distance']) for p in forwards),
        input_phases=len(phases),native_phases=len(native),
        max_ui_tick_duration_error=max((abs(p['input_hold_ui_ticks']-2*p['updates']) for p in native),default=None))


def summarize(raw,directory,route_overrides=()):
    replacements={}
    for target in route_overrides:
        path=target/'result.json';result=json.loads(path.read_text());speed=result['requested_speed']
        if speed in replacements:raise ValueError('Duplicate route override for a speed')
        replacements[speed]=(path,result)
    baseline=next(p for p in raw['profiles'] if p['requested_speed']==1 and p['status']=='complete')
    reference=motion(baseline);rows=[]
    for case in raw['profiles']:
        row=dict(requested_speed=case['requested_speed'],status=case.get('status'),checks_passed=False)
        rows.append(row)
        if case.get('status')!='complete':row['error']=case.get('error');continue
        values=motion(case);closed=case['closed_loop']
        turn_error=max(abs(values['turn_radians'][key]/reference['turn_radians'][key]-1) for key in ('2','3'))
        forward_error=abs(values['settled_forward']/reference['settled_forward']-1)
        route_file=directory/f"route_{case['requested_speed']:g}x"/'result.json'
        original_route=json.loads(route_file.read_text()) if route_file.exists() else None
        route=original_route
        if case['requested_speed'] in replacements:route_file,route=replacements[case['requested_speed']]
        route_passed=bool(route and route.get('status')=='complete' and
            all(route.get(key) is True for key in ('read_exit_verified','recovery_verified','gate_verified','gate_control_recovered'))
            and all(route.get('source_unchanged',{}).get(key) is True for key in ('source_save','source_settings')))
        row.update(values,measured_speed_x=median(w['simulated_seconds_per_wall_second'] for w in case['free_running']),
            mean_left_degrees=values['turn_radians']['2']*180/math.pi,
            mixed_sequence_forward_moves=closed['forward_moves'],
            turn_effect_change_percent=100*turn_error,settled_forward_change_percent=100*forward_error,
            decisions_per_second=closed['decisions_per_second'],route_passed=route_passed,route=route,
            route_artifact=str(route_file),initial_route=original_route if route is not original_route else None,
            input_duration_passed=values['native_phases']==values['input_phases']>0 and values['max_ui_tick_duration_error']<=2,
            direction_passed=closed['correct_turn_direction']==closed['turn_attempts']==32,
            motion_comparison_passed=turn_error<=.05 and forward_error<=.05,
            checks_passed=bool(closed['correct_turn_direction']==32 and closed['turn_attempts']==32 and
                values['isolated_forward_moves']==values['isolated_forward_attempts']==2 and len(case.get('resets',[]))==3 and
                all(r['health']==2000 for r in case['resets']) and
                values['native_phases']==values['input_phases']>0 and
                values['max_ui_tick_duration_error']<=2 and turn_error<=.05 and forward_error<=.05 and route_passed))
    return dict(training=False,tolerances=dict(mean_turn_relative=.05,settled_forward_relative=.05,native_ui_ticks=2),
        interpretation='Sampled speed coverage with bounded tolerances; not proof for every fractional speed or every action. Forward equivalence uses reset-isolated pulses; the long mixed sequence may meet obstacles, and its movement count is retained separately.',
        profiles=rows,passing_profiles=sum(r['checks_passed'] for r in rows),profile_count=len(rows),
        route_pass_count=sum(r.get('route_passed',False) for r in rows),
        native_duration_pass_count=sum(r.get('input_duration_passed',False) for r in rows),
        direction_pass_count=sum(r.get('direction_passed',False) for r in rows),
        motion_comparison_pass_count=sum(r.get('motion_comparison_passed',False) for r in rows),
        all_checks_passed=all(r['checks_passed'] for r in rows),
        source_unchanged=raw.get('source_unchanged'),private_settings_restored=raw.get('private_settings_restored'),
        training_stop_marker_preserved=raw.get('training_stop_marker_preserved'),resources=raw.get('resources'))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path)
    parser.add_argument('--route-overrides',type=Path,nargs='*',default=[]);args=parser.parse_args()
    report=summarize(json.loads((args.directory/'result.json').read_text()),args.directory,args.route_overrides)
    (args.directory/'matrix_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passing=report['passing_profiles'],total=report['profile_count'],profiles=[
        {key:row.get(key) for key in ('requested_speed','checks_passed','measured_speed_x','mean_left_degrees',
            'turn_effect_change_percent','settled_forward_change_percent','max_ui_tick_duration_error','route_passed','error')}
        for row in report['profiles']]),indent=2))


if __name__=='__main__':main()
