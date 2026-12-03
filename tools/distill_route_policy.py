"""Consolidate explicitly approved teacher distributions into one CleanRL actor."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from tools.route_consolidation import load_route_policy
from tools.storage_guard import StorageGuard


def kl_rows(logits,targets):
    return (targets*(targets.clamp_min(1e-8).log()-torch.log_softmax(logits,dim=-1))).sum(dim=-1)


def validate_data(data):
    obs=data['observations'];targets=data['targets'];phase=data['phases'];ids=data['route_ids']
    if obs.ndim!=2 or obs.shape[1]!=90 or targets.shape!=(len(obs),7) or phase.shape!=(len(obs),) or ids.shape!=(len(obs),):raise ValueError('Teacher layout mismatch')
    if not np.isfinite(obs).all() or not np.isfinite(targets).all() or (targets<0).any() or not np.allclose(targets.sum(1),1,atol=1e-5):raise ValueError('Invalid teacher distributions')
    valid=ids%4==3;train=~valid
    if not all(np.any((phase==p)&mask) for mask in (train,valid) for p in range(3)):raise ValueError('Every phase needs separate training and held-out routes')
    return train,valid


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--collection',type=Path,required=True)
    parser.add_argument('--seed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=100);a=parser.parse_args();torch.set_num_threads(1)
    if not 1<=a.epochs<=200:raise ValueError('Use one to two hundred bounded distillation epochs')
    report=json.loads((a.collection/'result.json').read_text())
    if report['status']!='complete' or not report['all_workers_stopped'] or not all(report['source_unchanged'].values()):raise ValueError('Safe completed teacher collection required')
    data_path=a.collection/'teacher_dataset.npz'
    with np.load(data_path) as archive:data={key:archive[key] for key in archive.files}
    train,valid=validate_data(data)
    model,saved=load_route_policy(a.seed)
    if not saved['configuration']['environment'].get('unified_route') or saved['configuration']['environment'].get('frozen_pickup_prefix'):raise ValueError('Student seed must be unified without controller switching')
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    model.actor.requires_grad_(True);model.actor.train();optimizer=torch.optim.Adam(model.actor.parameters(),lr=3e-4)
    obs=torch.from_numpy(data['observations']);targets=torch.from_numpy(data['targets'])
    groups=[torch.from_numpy(np.flatnonzero(train&(data['phases']==p))) for p in range(3)]
    held=[torch.from_numpy(np.flatnonzero(valid&(data['phases']==p))) for p in range(3)]
    generator=torch.Generator().manual_seed(300001);steps=max(20,min(100,math.ceil(int(train.sum())/192)));began=time.monotonic();curve=[];best=float('inf');best_state=None;flat=0
    def evaluate():
        with torch.no_grad():return [float(kl_rows(model.actor(obs[index]),targets[index]).mean()) for index in held]
    before=evaluate();best=sum(before)/3;best_state=copy.deepcopy(model.state_dict())
    for epoch in range(a.epochs):
        guard.check(force=True)
        if time.monotonic()-began>600:raise TimeoutError('Distillation ten-minute wall bound reached')
        for _ in range(steps):
            batch=torch.cat([index[torch.randint(len(index),(64,),generator=generator)] for index in groups])
            loss=kl_rows(model.actor(obs[batch]),targets[batch]).mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite distillation loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
        losses=evaluate();score=sum(losses)/3;curve.append(dict(epoch=epoch+1,held_out_kl=losses,mean=score))
        if score<best-1e-5:best=score;flat=0;best_state=copy.deepcopy(model.state_dict())
        else:flat+=1
        if epoch%10==0:print(json.dumps(curve[-1]),flush=True)
        if flat>=12:break
    saved['agent']=best_state;saved['optimizer']['state']={};saved['arguments'].update(learning_rate=5e-5,anneal_lr=False,ent_coef=.001,target_kl=.01)
    for group in saved['optimizer']['param_groups']:group['lr']=5e-5
    saved['configuration']['policy_consolidation']=dict(method='Phase-balanced supervised KL distillation; explicitly user-approved',
        dataset=str(data_path.resolve()),sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),teacher_controller_at_inference=False,
        source=str(a.seed.resolve()),held_out_routes='route_id modulo four equals three; no row-level split',
        frozen_evaluation=False,ppo_finetuning=dict(learning_rate=5e-5,anneal_lr=False,ent_coef=.001,target_kl=.01))
    torch.save(saved,a.output/'student.pt')
    result=dict(status='complete',one_student_actor=True,teacher_policy_switching_at_deployment=False,imitation=True,
        phases=['pickup','ui','exit'],training_rows=int(train.sum()),held_out_rows=int(valid.sum()),before_kl=before,best_kl=best,
        epochs=len(curve),curve=curve,wall_seconds=time.monotonic()-began,student=str((a.output/'student.pt').resolve()),
        dataset_sha256=saved['configuration']['policy_consolidation']['sha256'],live_success_unknown=True)
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='curve'}),flush=True)


if __name__=='__main__':main()
