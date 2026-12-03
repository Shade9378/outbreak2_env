"""Compare sampler throughput only after checking identical observed trajectories."""
import argparse
import json
from pathlib import Path
from statistics import median
from tools.summarize_frozen_speed import compare_traces
from tools.summarize_spatial_retest import exact


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
    reference=None;rows=[];checks=[];hashes=set()
    for speed in (1,10):
        for profile in ('reference','lean','batch'):
            directory=args.directory/f'{profile}_{speed}x';report=json.loads((directory/'evaluation.json').read_text())
            case=report['cases'][0];hashes.add(case['sha256'])
            if report['status']!='complete' or report['training'] is not False or not case['checkpoint_unchanged'] or not report['private_process_stopped'] or not all(report['source_unchanged'].values()):raise ValueError('Incomplete or unsafe benchmark')
            events=[json.loads(line) for line in (directory/'trace_00.jsonl').read_text().splitlines()]
            for trial in range(3):
                steps=[e for e in events if e['kind']=='step' and e['trial']==trial]
                if len(steps)!=80:raise ValueError('Require eighty measured decisions')
                if reference is None:reference=steps
                comparison=compare_traces(reference,steps)
                checks.append(dict(speed=speed,profile=profile,trial=trial,exact=exact(comparison,80) and comparison['maximum_observation_difference']==0,comparison=comparison))
            episodes=case['episodes'];total=sum(e['decisions'] for e in episodes);wall=sum(e['wall_seconds'] for e in episodes)
            metrics={key:sum(e['profile'][key] for e in episodes) for key in episodes[0]['profile']}
            rows.append(dict(speed=speed,profile=profile,snapshot_fields=case['sampler']['snapshot_fields'],decisions=total,wall_seconds=wall,
                decisions_per_second=total/wall,median_episode_seconds=median(e['wall_seconds'] for e in episodes),
                requests_per_decision=metrics['pine_requests']/total,request_bytes_per_decision=metrics['pine_request_bytes']/total,
                nested_profile=metrics,batches=episodes[-1]['batch_totals'],commit_limit_growth_bytes=report['resources']['commit_limit_growth_bytes']))
    passed=len(hashes)==1 and all(c['exact'] for c in checks)
    result=dict(training=False,correctness_passed=passed,profiles=rows,checks=checks,
        timing_note='Counters are nested wall times; do not add read, encode and RPC times as exclusive costs')
    (args.directory/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(correctness_passed=passed,profiles=[{k:r[k] for k in ('speed','profile','decisions_per_second','requests_per_decision','request_bytes_per_decision','batches')} for r in rows]),indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
