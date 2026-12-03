"""Summarize V4's completed budget and responses after observed failed forward."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def records(folder):
    paths=sorted(folder.glob('steps.jsonl*'),key=lambda p:0 if p.name=='steps.jsonl' else int(p.suffix[1:]),reverse=True)
    for path in paths:
        with path.open() as stream:
            for line in stream:yield json.loads(line)


def next_actions(rows):
    counts=Counter()
    for before,after in zip(rows,rows[1:]):
        feedback=before['info'].get('navigation_feedback')
        if feedback and feedback[10] and feedback[8]:counts[str(after['action'])]+=1
    return dict(counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    summary=json.loads((root/'training/summary.json').read_text())
    settings=json.loads((root/'training/run_config.json').read_text())
    if summary['status']!='complete' or summary['steps_this_run']!=2048 or summary['updates_this_run']!=16:
        raise ValueError('Completed declared budget required')
    if summary['device']!='cpu' or not settings['environment'].get('navigation_feedback') or settings['arguments']['clip_vloss'] is not False:
        raise ValueError('Require V4 CPU feedback configuration')
    credit=[row for row in records(root/'training') if row['kind']=='credit_assignment']
    if len(credit)!=2048 or any(len(row['navigation_pose'])!=7 or len(row['navigation_feedback'])!=11 for row in credit):
        raise ValueError('Missing or malformed credit/feedback data')
    training_responses=Counter(str(row['action']) for row in credit if row['navigation_feedback'][10] and row['navigation_feedback'][8])
    phases={};responses={}
    for name in ('evaluation','extended'):
        path=root/name/'evaluation.json'
        if not path.exists():continue
        phases[name]=json.loads(path.read_text())
        if phases[name]['status']!='complete':raise ValueError('Evaluation incomplete')
        groups=defaultdict(list)
        for row in records(root/name):
            if row['kind']=='policy_step':groups[(row['method'],row['trial'])].append(row)
        responses[name]={method+':'+str(trial):next_actions(rows) for (method,trial),rows in groups.items()}
    if 'evaluation' not in phases:raise ValueError('Primary evaluation required')
    if not any(row['task_success'] for row in phases['evaluation']['episodes']) and 'extended' not in phases:
        raise ValueError('Declared extension required')
    result=dict(status='complete',training=json.loads((root/'result.json').read_text()),runtime=summary,
        phases=phases,credit_records=len(credit),training_actions_after_failed_forward=dict(training_responses),
        evaluation_actions_after_failed_forward=responses,
        final_metrics=json.loads((root/'training/updates.jsonl').read_text().splitlines()[-1]),
        checkpoint_sha256=hashlib.sha256((root/'training/last.pt').read_bytes()).hexdigest(),
        limitation='One seed,small evaluations;turn counts describe behavior,not proof turning is optimal or caused success')
    with (root/'experiment.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ('training','runtime','phases')}),flush=True)


if __name__=='__main__':main()
