"""Summarize measured speed separately from requested speed labels."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean,median


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
    raw=json.loads((args.directory/'result.json').read_text());rows=[]
    baseline=next(case for case in raw['profiles'] if case['requested_speed']==1)
    baseline_angle=mean(step['heading_delta_radians'] for step in baseline['steps'] if step['action']==2)
    for case in raw['profiles']:
        if case.get('status')!='complete':
            rows.append(dict(requested_speed=case['requested_speed'],error=case.get('error')));continue
        closed=case['closed_loop']
        angle=mean(step['heading_delta_radians'] for step in case['steps'] if step['action']==2)
        rows.append(dict(requested_speed=case['requested_speed'],effective_mode=case['effective_mode'],
            measured_game_speed_x=median(item['simulated_seconds_per_wall_second'] for item in case['free_running']),
            decisions_per_second=closed['decisions_per_second'],
            decision_speedup_x=closed['decisions_per_second']/baseline['closed_loop']['decisions_per_second'],
            turn_checks_passed=closed['correct_turn_direction'],turn_checks_total=closed['turn_attempts'],
            forward_moves=closed['forward_moves'],mean_left_turn_degrees=angle*180/math.pi,
            mean_turn_effect_change_percent=(angle/baseline_angle-1)*100,
            logged_hold_overshoot_max=closed['hold_overshoot_max'],timed_resets=len(case['resets'])))
    routes=[]
    for directory in sorted(args.directory.glob('route_*')):
        path=directory/'result.json'
        if directory.is_dir() and path.exists():routes.append(dict(artifact=directory.name,**json.loads(path.read_text())))
    report=dict(training=False,profiles=rows,routes=routes,resources=raw['resources'],
        source_unchanged=raw['source_unchanged'],training_stop_marker_preserved=raw.get('training_stop_marker_preserved'),
        route_passes=sum(r.get('status')=='complete' and r.get('gate_control_recovered') is True for r in routes),
        route_attempts=len(routes))
    (args.directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(profiles=rows,routes=[dict(artifact=r['artifact'],status=r['status'],error=r.get('error')) for r in routes]),indent=2))


if __name__=='__main__':main()
