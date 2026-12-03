"""CUDA library smoke matrix; diagnostic fixtures are not expert demonstrations."""
import argparse
import json
from pathlib import Path
import sys
import gc
from unittest.mock import patch
import numpy as np
from tests.test_learning_pipeline import recording,binding,scenario
from src.data_pipeline.demonstrations import export_session
from src.data_pipeline.offline_dataset import sha256
from tools import train_offline


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--real-export',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=args.resume)
    modern=[]
    for i in range(2):
        target=args.output/('modern_export_'+str(i))
        if args.resume and (target/'manifest.json').exists():
            modern.append(target);continue
        source=recording(args.output,'synthetic_modern_'+str(i),identity=i+1)
        metadata=json.loads((source/'session.json').read_text())
        metadata['settings']['diagnostic_synthetic']=True
        (source/'session.json').write_text(json.dumps(metadata))
        export_session(source,target,binding('modern'),scenario(),dict(verified=True,outcome='failure',end_ns=800_000_000))
        m=json.loads((target/'manifest.json').read_text());n=m['report']['exported']
        for name in ('pixels','next_pixels'):
            pixels=np.arange(n*3072,dtype=np.uint8).reshape(n,1,48,64)
            np.save(target/(name+'.npy'),pixels)
        m['vision']={name+'_sha256':sha256(target/(name+'.npy')) for name in ('pixels','next_pixels')}
        (target/'manifest.json').write_text(json.dumps(m));modern.append(target)
    results=[]
    try:
        for family in ('tank','modern'):
            for algorithm in (('bc','cql') if family=='tank' else ('bc','iql')):
                for mode in ('state','visual','hybrid'):
                    output=args.output/(family+'_'+algorithm+'_'+mode)
                    candidates=[output]+sorted(args.output.glob(output.name+'_retry*'))
                    completed=[q for q in candidates if (q/'run.json').exists() and
                               (lambda r:r.get('status')=='completed' and r.get('reload_verified'))(json.loads((q/'run.json').read_text()))]
                    if completed:output=completed[-1]
                    previous=json.loads((output/'run.json').read_text()) if (output/'run.json').exists() else None
                    if previous and previous.get('status')=='completed' and previous.get('reload_verified'):
                        results.append(dict(family=family,algorithm=algorithm,mode=mode,status=previous['status'],
                            updates=previous['updates'],reload_verified=True,path=str(output)))
                        continue
                    original=output;suffix=1
                    while output.exists():
                        output=args.output/(original.name+'_retry'+str(suffix));suffix+=1
                    command=['train_offline','--datasets',str(args.real_export if family=='tank' else modern[0]),
                             '--output',str(output),'--algorithm',algorithm,'--observation-mode',mode,
                             '--steps','8','--batch-size','4','--device','cuda','--allow-diagnostic']
                    if family=='modern':command+=['--validation',str(modern[1])]
                    with patch.object(sys,'argv',command):train_offline.main()
                    r=json.loads((output/'run.json').read_text())
                    if output.name!='tank_bc_state':
                        (output/'model.d3').unlink();r['model_retained']=False
                        r['retention_reason']='Disposable smoke model; reload and hash already verified'
                        (output/'run.json').write_text(json.dumps(r,indent=2)+'\n')
                    results.append(dict(family=family,algorithm=algorithm,mode=mode,status=r['status'],
                                        updates=r['updates'],reload_verified=r['reload_verified'],path=str(output)))
                    gc.collect()
                    import torch
                    torch.cuda.empty_cache()
    finally:
        (args.output/'report.json').write_text(json.dumps(dict(runs=results,
            passed=len(results)==12 and all(r['reload_verified'] and r['status']=='completed' for r in results),
            policy_quality_verified=False),indent=2)+'\n')


if __name__=='__main__':main()
