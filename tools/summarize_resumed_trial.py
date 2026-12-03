"""Combine the completed CPU continuation, resource profile and frozen evaluations."""
import argparse
import hashlib
import json
from pathlib import Path
from tools.summarize_memory_profile import trend


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    result=json.loads((args.root/'result.json').read_text())
    training=json.loads((args.root/'training/summary.json').read_text())
    if result['status']!='complete' or training['checkpoint_saved_updates']!=16:
        raise ValueError('Completed optimized budget required')
    phases={}
    for name in ('evaluation','extended'):
        path=args.root/name/'evaluation.json'
        if path.exists():
            phases[name]=json.loads(path.read_text())
            if phases[name]['status']!='complete':raise ValueError('Evaluation incomplete')
    if 'evaluation' not in phases:raise ValueError('Primary evaluation required')
    if not any(row['task_success'] for row in phases['evaluation']['episodes']) and 'extended' not in phases:
        raise ValueError('Declared no-arrival extension required')
    samples=[json.loads(line) for line in (args.root/'training/memory_samples.jsonl').read_text().splitlines()]
    warm=[row for row in samples if row['wall_seconds']>=60]
    profiles={}
    for name,value in (('trainer',lambda row:row['trainer']['last_snapshot']['process']['private_bytes']),
                       ('emulator',lambda row:row['emulator']['private_bytes'])):
        profiles[name]=dict(min_private_bytes=min(map(value,samples)),max_private_bytes=max(map(value,samples)),
            postwarmup=trend([(row['wall_seconds']*1000,value(row)) for row in warm]))
    checkpoint=args.root/'training/last.pt'
    output=dict(status='complete',training=result,budget=result['accounting'],phases=phases,
        memory_profiles=profiles,commit_limits=sorted({row['trainer']['last_snapshot']['memory']['commit_limit'] for row in samples}),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        limitation='Finite-window memory evidence; one scratch lineage resumed across device/Torch versions,small evaluation count')
    with (args.root/'experiment.json').open('x') as stream:json.dump(output,stream,indent=2);stream.write('\n')
    print(json.dumps({key:value for key,value in output.items() if key not in ('phases','training')}),flush=True)


if __name__=='__main__':main()
