import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch
from tools import train_offline,evaluate_offline


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    results={}
    base=['train_offline','--datasets',str(args.dataset),'--allow-diagnostic','--device','cpu','--steps','2']
    target=args.output/'leaked'
    try:
        with patch.object(sys,'argv',base+['--validation',str(args.dataset),'--output',str(target)]):train_offline.main()
    except ValueError as exc:
        results['leakage_rejected']='leakage' in str(exc) and not target.exists()
    stop=args.output/'stop';stop.write_text('guard test')
    try:
        with patch.object(sys,'argv',base+['--output',str(args.output/'stop_run'),'--stop-file',str(stop)]):train_offline.main()
    except SystemExit as exc:results['existing_stop_rejected']=exc.code==2 and not (args.output/'stop_run').exists()
    stop.unlink();target=args.output/'expired'
    with patch.object(sys,'argv',base+['--output',str(target),'--max-seconds','0.000001']):train_offline.main()
    run=json.loads((target/'run.json').read_text())
    results['deadline_honored']=run['status']=='stopped' and run['updates']<=1
    untrained=args.output/'untrained_fixture';untrained.mkdir()
    (untrained/'run.json').write_text(json.dumps(dict(status='completed',reload_verified=True,updates=0)))
    try:
        command=['evaluate_offline','--synthetic','--run',str(untrained),'--output',str(args.output/'untrained_eval')]
        with patch.object(sys,'argv',command):evaluate_offline.main()
    except SystemExit as exc:
        results['untrained_model_rejected']=exc.code==2 and not (args.output/'untrained_eval').exists()
    (target/'model.d3').unlink()
    run['model_retained']=False;run['retention_reason']='Disposable deadline fixture; zero or one update permitted by clock resolution'
    (target/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    results['passed']=len(results)==4 and all(results.values())
    (args.output/'report.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results),flush=True)
    if not results['passed']:raise AssertionError('Offline guard check failed')


if __name__=='__main__':main()
