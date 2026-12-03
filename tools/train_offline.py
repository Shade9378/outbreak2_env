"""Train released d3rlpy BC/CQL/IQL on quality-filtered recording exports."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from src.data_pipeline.offline_dataset import load_exports,replay_buffer,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',type=Path,required=True)
    p.add_argument('--validation',nargs='+',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--algorithm',choices=['bc','cql','iql'],default='bc')
    p.add_argument('--observation-mode',choices=['state','visual','hybrid'],default='state')
    p.add_argument('--history',type=int,default=4)
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--max-seconds',type=float,default=3600)
    p.add_argument('--stop-file',type=Path,default=Path('STOP_POLICY'))
    p.add_argument('--allow-diagnostic',action='store_true')
    args=p.parse_args()
    if args.steps<1 or args.batch_size<1 or not 0<=args.gamma<=1 or not np.isfinite(args.max_seconds) or args.max_seconds<=0:
        p.error('Positive steps, batch size and time limit; gamma in [0,1] required')
    if args.output.exists() or args.stop_file.exists():p.error('Output or stop file already exists')
    import d3rlpy
    import torch
    from d3rlpy.algos import DiscreteBCConfig, BCConfig, DiscreteCQLConfig, IQLConfig
    from d3rlpy.models.encoders import VectorEncoderFactory
    from d3rlpy.preprocessing import StandardObservationScaler
    if d3rlpy.__version__!='2.8.1':raise RuntimeError('Use pinned d3rlpy 2.8.1')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(2);d3rlpy.seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    options=dict(algorithm=args.algorithm,mode=args.observation_mode,history=args.history,allow_diagnostic=args.allow_diagnostic)
    data=load_exports(args.datasets,**options)
    validation=load_exports(args.validation,**options) if args.validation else None
    if validation:
        if validation.interface != data.interface:raise ValueError('Validation interface differs')
        identities={tuple(s['identity']) for s in data.sources}
        if identities & {tuple(s['identity']) for s in validation.sources}:raise ValueError('Training/validation recording leakage')
    dataset=replay_buffer(data)
    common=dict(batch_size=args.batch_size,gamma=args.gamma,observation_scaler=StandardObservationScaler())
    encoder=VectorEncoderFactory(hidden_units=[128,128])
    if args.algorithm=='bc':
        cls=DiscreteBCConfig if data.interface['action_mode']=='tank' else BCConfig
        config=cls(**common,encoder_factory=encoder)
    elif args.algorithm=='cql':config=DiscreteCQLConfig(**common,encoder_factory=encoder)
    else:config=IQLConfig(**common,actor_encoder_factory=encoder,critic_encoder_factory=encoder,value_encoder_factory=encoder)
    learner=config.create(device='cuda:0' if args.device=='cuda' else 'cpu:0')
    learner.build_with_dataset(dataset)
    learner.observation_scaler.fit_with_transition_picker(dataset.episodes,dataset.transition_picker)
    args.output.mkdir(parents=True)
    report=dict(schema='outbreak.offline_run.v1',status='running',library='d3rlpy',version=d3rlpy.__version__,
        algorithm=args.algorithm,interface=data.interface,device=args.device,seed=args.seed,gamma=args.gamma,
        torch_version=str(torch.__version__),numpy_version=np.__version__,batch_size=args.batch_size,
        network_hidden_units=[128,128],float32_matmul_precision=torch.get_float32_matmul_precision(),
        sources=data.sources,validation_sources=validation.sources if validation else [],
        selected_transitions=len(data.actions),requested_updates=args.steps,updates=0,
        limitations=['Diagnostic recordings do not establish policy quality','Discount is per recorded decision, not elapsed wall time',
                      'No automatic conversion of human input into semantic macro labels','No automatic CleanRL PPO weight transfer'])
    start=time.monotonic();losses=[]
    try:
        for step in range(args.steps):
            if args.stop_file.exists() or time.monotonic()-start>=args.max_seconds:
                report['status']='stopped';break
            metrics=learner.update(dataset.sample_transition_batch(args.batch_size))
            if not all(np.isfinite(v) for v in metrics.values()):raise FloatingPointError('Nonfinite offline loss')
            losses.append(dict(step=step+1,**{k:float(v) for k,v in metrics.items()}));report['updates']=step+1
        else:report['status']='completed'
        learner.save(str(args.output/'model.d3'))
        report['model_sha256']=sha256(args.output/'model.d3')
        loaded=d3rlpy.load_learnable(str(args.output/'model.d3'),device='cpu:0')
        probe=data.observations[:min(16,len(data.actions))]
        predicted=learner.predict(probe);restored=loaded.predict(probe)
        report['reload_max_abs_difference']=float(np.max(np.abs(predicted-restored)))
        if not np.allclose(predicted,restored,atol=1e-5,rtol=1e-5):raise AssertionError('Reload changed predictions')
        report['reload_verified']=True
        if validation:
            predicted=loaded.predict(validation.observations)
            report['validation_action_agreement']=float(np.mean(predicted.reshape(-1)==validation.actions.reshape(-1))) if data.interface['action_mode']=='tank' else None
            report['validation_action_mse']=float(np.mean((predicted.reshape(validation.actions.shape)-validation.actions)**2))
    except BaseException as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        report['elapsed_s']=time.monotonic()-start
        (args.output/'losses.json').write_text(json.dumps(losses,indent=2)+'\n')
        (args.output/'run.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
