"""Summarize completed V3 training, diagnostics and separately bounded evaluations."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    summary=json.loads((args.root/'training/summary.json').read_text())
    settings=json.loads((args.root/'training/run_config.json').read_text())
    if summary['status']!='complete' or summary['steps_this_run']!=2048 or summary['updates_this_run']!=16:
        raise ValueError('Require complete declared scratch budget')
    if settings['arguments']['clip_vloss'] is not False or summary['device']!='cpu':
        raise ValueError('Require V3 CPU settings')
    phases={}
    for name in ('evaluation','extended'):
        path=args.root/name/'evaluation.json'
        if path.exists():
            phases[name]=json.loads(path.read_text())
            if phases[name]['status']!='complete':raise ValueError('Evaluation incomplete')
    if 'evaluation' not in phases:raise ValueError('Primary evaluation required')
    if not any(row['task_success'] for row in phases['evaluation']['episodes']) and 'extended' not in phases:
        raise ValueError('Declared no-arrival extension required')
    metrics=[json.loads(line) for line in (args.root/'training/updates.jsonl').read_text().splitlines()]
    credit=0
    for path in (args.root/'training').glob('steps.jsonl*'):
        with path.open() as stream:
            for line in stream:credit+=int(json.loads(line)['kind']=='credit_assignment')
    result=dict(status='complete',training=json.loads((args.root/'result.json').read_text()),
        runtime=summary,phases=phases,credit_records=credit,
        gradient_metrics={key:dict(mean=statistics.mean(row[key] for row in metrics),
            min=min(row[key] for row in metrics),max=max(row[key] for row in metrics))
            for key in metrics[0] if key.startswith('optimization_')},
        final_metrics=metrics[-1],checkpoint_sha256=hashlib.sha256((args.root/'training/last.pt').read_bytes()).hexdigest(),
        limitation='Single scratch seed,small evaluations; old V2 lineage is not a matched fresh CPU control')
    if credit!=2048:raise ValueError('Expected one retained credit record per optimized transition')
    with (args.root/'experiment.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ('runtime','phases','training')}),flush=True)


if __name__=='__main__':main()
