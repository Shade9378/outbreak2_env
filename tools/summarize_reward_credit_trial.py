"""Combine a resource-stopped scratch run and its separately labeled evaluations."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    training=json.loads((args.root/'training/summary.json').read_text())
    phases={name:json.loads((args.root/name/'evaluation.json').read_text())
            for name in ('evaluation','extended')}
    if any(row['status']!='complete' for row in phases.values()):raise ValueError('Evaluation incomplete')
    checkpoint=args.root/'training/last.pt'
    result=dict(status='training_resource_stopped_evaluations_complete',training_requested_decisions=2048,
        training_result=json.loads((args.root/'result.json').read_text()),
        training_actual_decisions=training['steps_this_run'],optimizer_updates=training['updates_this_run'],
        optimizer_used_decisions=training['updates_this_run']*128,
        resource_stop_reason=training['resource_stop_reason'],
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        no_full_budget_claim=True,no_demonstrations=True,
        phases={name:dict(aggregate=row['aggregate'],episodes=row['episodes'],
            source_unchanged=row['source_unchanged'],wall_seconds=row['wall_seconds'],
            storage_guard=row['storage_guard']) for name,row in phases.items()},
        limitation='One partially trained policy; small trials; primary and extended phases must remain separate')
    destination=args.root/'experiment.json'
    with destination.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({key:value for key,value in result.items() if key!='phases'}),flush=True)


if __name__=='__main__':main()
