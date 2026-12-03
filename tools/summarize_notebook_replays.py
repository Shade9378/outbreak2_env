"""Compare the common recorded approach before orientation/wait interventions."""
import argparse
import json
import math
from pathlib import Path
from tools.summarize_frozen_speed import compare_traces
from tools.summarize_spatial_retest import exact


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    plan=json.loads((a.directory/'replay_plan.json').read_text());prefix=len(plan['prefix']);reference=None;rows=[]
    for name in ('replay_turn0','replay_turn2','replay_turn4','replay_wait12','replay_turn_back'):
        directory=a.directory/name;report=json.loads((directory/'evaluation.json').read_text())
        if report['status']!='complete' or report['training'] is not False or not report['private_process_stopped'] or not all(report['source_unchanged'].values()):raise ValueError('Incomplete or unsafe diagnostic')
        case=report['cases'][0]
        if not case['checkpoint_unchanged']:raise ValueError('Source model changed')
        events=[json.loads(s) for s in (directory/'trace_00.jsonl').read_text().splitlines()]
        steps=[r for r in events if r['kind']=='step'];common=steps[:prefix]
        if reference is None:reference=common
        comparison=compare_traces(reference,common)
        same=exact(comparison,prefix) and comparison['maximum_observation_difference']==0
        pose=steps[-1]['next_pose'];x=11912+1000*pose[0];z=11109+1000*pose[2]
        angle=(math.atan2(14430-x,14470-z)-math.atan2(pose[3],pose[4])+math.pi)%(2*math.pi)-math.pi
        rows.append(dict(name=name,shared_prefix_exact=same,comparison=comparison,
            recorded_approach_maximum_pose_difference=max(abs(x-y) for x,y in zip(common[-1]['next_pose'],plan['last_pose'])),
            success=case['episodes'][0]['success'],decisions=len(steps),final_position=[x,z],
            final_heading_error_deg=angle*180/math.pi,final_game_counter=steps[-1].get('game_counter'),
            post_prefix_updates=sum(r['elapsed_updates'] for r in steps[prefix:]),
            commit_limit_growth_bytes=report['resources']['commit_limit_growth_bytes']))
    passed=all(r['shared_prefix_exact'] and r['recorded_approach_maximum_pose_difference']==0 for r in rows)
    result=dict(training=False,prefix_decisions=prefix,prefix_verified=passed,controls=rows,
        assessment='Heading intervention enabled acquisition at one reproducible recorded pose; waiting alone did not',
        limitation='Single pose at 10x; does not establish exact interaction angle/range or learned policy improvement')
    (a.directory/'replay_comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
