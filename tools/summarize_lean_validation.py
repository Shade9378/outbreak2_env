"""Check optimized traces against the retained rich-reader reference."""
import argparse
import json
from pathlib import Path
from tools.summarize_frozen_speed import summarize,compare_traces
from tools.summarize_spatial_retest import exact


def main():
    parser=argparse.ArgumentParser()
    for name in ('benchmark','policy','reference','route-slow','route-fast'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    benchmark=json.loads((args.benchmark/'benchmark.json').read_text())
    policy=summarize(args.policy);reference=summarize(args.reference)
    checks=[]
    for label in ('a_1x','a_10x','b_10x','b_1x'):
        def trials(directory):
            rows={}
            for line in (directory/label/'trace_00.jsonl').read_text().splitlines():
                event=json.loads(line)
                if event['kind']=='step':rows.setdefault(event['seed'],[]).append(event)
            return rows
        old,new=trials(args.reference),trials(args.policy)
        if set(old)!=set(new):raise ValueError('Reference seeds differ')
        for seed in old:
            comparison=compare_traces(old[seed],new[seed])
            checks.append(dict(block=label,seed=seed,decisions=len(new[seed]),comparison=comparison,
                exact=len(old[seed])==len(new[seed]) and exact(comparison,len(old[seed])) and comparison['maximum_observation_difference']==0))
    routes=[]
    for directory in (args.route_slow,args.route_fast):
        report=json.loads((directory/'result.json').read_text())
        passed=report['status']=='complete' and report['training'] is False and report['private_process_stopped'] and report['private_settings_restored'] and all(report['source_unchanged'].values()) and all(report.get(k) is True for k in ('read_exit_verified','recovery_verified','gate_verified','gate_control_recovered'))
        routes.append(dict(directory=str(directory),passed=passed,report=report))
    passed=benchmark['correctness_passed'] and policy['checkpoint_sha256']==reference['checkpoint_sha256'] and all(c['exact'] for c in checks) and all(r['passed'] for r in routes)
    result=dict(training=False,passed=passed,benchmark=benchmark,policy=policy,rich_reference_checks=checks,routes=routes,
        limitation='Tested pose-navigation paths only; scripted route success does not establish learned notebook/gate mastery or arbitrary-state equivalence')
    (args.policy/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.policy/'comparison.json').write_text(json.dumps(policy,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,rich_reference_checks=len(checks),aggregate=policy['aggregate'],routes=[dict(directory=r['directory'],passed=r['passed']) for r in routes]),indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
