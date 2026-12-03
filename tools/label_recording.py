"""Write user-verified episode labels without modifying raw recording streams."""
import argparse
import json
from pathlib import Path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('session',type=Path)
    p.add_argument('--outcome',choices=['success','failure','interrupted','unknown'],required=True)
    p.add_argument('--end-ns',type=int);p.add_argument('--verified',action='store_true')
    p.add_argument('--output',type=Path);p.add_argument('--note',default='')
    a=p.parse_args()
    if a.verified and a.outcome in ('success','failure') and a.end_ns is None:p.error('Verified terminal labels need the reviewed end timestamp --end-ns')
    output=a.output or a.session/'episode_annotations.json'
    result=dict(outcome=a.outcome,verified=a.verified,end_ns=a.end_ns,invalid_intervals=[],notes=a.note)
    with output.open('x',encoding='utf-8') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(output)
