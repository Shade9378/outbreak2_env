"""replay a retained failed episode with policy and original files stay unchanged"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from tools.benchmark_parallel_sampler import Worker,clone_instance,PROJECT,digest
from tools.bounded_log import navigation_pose
from tools.cleanrl_runtime import json_default
from tools.route_consolidation import load_route_policy
from tools.storage_guard import StorageGuard,windows_memory,GIB,ResourceLimitError


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--low-memory',action='store_true')
    parser.add_argument('--probe-recovery',action='store_true')
    parser.add_argument('--probe-wait',action='store_true');a=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    output=a.output.resolve();run=a.run.resolve();training=run/'training'
    if output.exists() or not output.is_relative_to((PROJECT/'derived/verification').resolve()):raise ValueError('Use a new private verification directory')
    guard=StorageGuard(output);guard.check(force=True);output.mkdir(parents=True)
    saved=torch.load(training/'last.pt',map_location='cpu',weights_only=True)
    candidate=sorted(training.glob('candidate_*.pt'))[-1]
    previous=torch.load(candidate,map_location='cpu',weights_only=True)
    if not all(torch.equal(v,previous['agent'][k]) for k,v in saved['agent'].items()):raise ValueError('Candidate actor differs from failed-step actor')
    count=saved['global_step']-previous['global_step'];torch.set_rng_state(previous['torch_rng'])
    for _ in range(count):torch.multinomial(torch.ones(1,7),1)
    before_failed=torch.get_rng_state();torch.multinomial(torch.ones(1,7),1)
    if not torch.equal(torch.get_rng_state(),saved['torch_rng']):raise ValueError('Failed action RNG reconstruction did not match')
    episodes=[json.loads(line) for line in (training/'episodes.jsonl').read_text().splitlines()]
    first=episodes[-1]['end_step']+1;rows={}
    for path in [training/f'steps.jsonl.{i}' for i in (4,3,2,1)]+[training/'steps.jsonl']:
        if not path.exists():continue
        for line in path.open():
            row=json.loads(line)
            if row.get('kind')=='policy_step' and first<=row['step']<=saved['global_step']:rows[row['step']]=row
    if sorted(rows)!=list(range(first,saved['global_step']+1)):raise ValueError('Full failed episode is not retained')
    policy,_=load_route_policy(training/'last.pt')
    config=saved['configuration']['environment'];template=json.loads((PROJECT/'derived/training/emulator/instance.json').read_text())
    protected=[training/'last.pt',Path(template['source_save']),Path(template['source_settings'])]
    protected.extend(Path(p) for p in template.get('source_card_hashes',{}))
    hashes={str(p):digest(p) for p in protected}
    worker=Worker(clone_instance(template,config,output/'worker_0',0));began=time.monotonic()
    report=dict(status='starting',known_actions=len(rows),rng_reconstructed=True,training=False)
    def check():
        guard.check()
        if windows_memory()['physical_available']<1.5*GIB:raise ResourceLimitError('Physical RAM reserve: 1.5 GiB')
        if time.monotonic()-began>900 or (PROJECT/'STOP_PARALLEL_TRAINING').exists():raise KeyboardInterrupt()
    try:
        check()
        if windows_memory()['physical_available']<2.75*GIB:raise ResourceLimitError('Prelaunch RAM reserve: 2.75 GiB')
        worker.boot(100,lambda:time.monotonic()-began>900)
        obs,info=worker.env.reset()
        for index,step in enumerate(sorted(rows)):
            row=rows[step]
            check();obs,_,term,trunc,info=worker.env.step(np.int64(row['action']))
            pose=navigation_pose(obs,worker.env.interface)
            if pose!=row['navigation_pose'] or info['diagnostics']['room']!=row['info']['room']:
                report.update(status='replay_diverged',at_step=row['step'],expected_pose=row['navigation_pose'],actual_pose=pose);return
            if term or trunc:raise RuntimeError('Replay ended before failed action')
            if index%512==0:(output/'progress.json').write_text(json.dumps(dict(replayed=index+1,total=len(rows)))+'\n')
        torch.set_rng_state(before_failed)
        with torch.no_grad():action=int(policy.get_action_and_value(torch.as_tensor(obs)[None])[0].item())
        report.update(replay_exact=True,failed_action=action)
        from src.environment.observations import PLAYER_FIELDS
        backend=worker.env.unwrapped.backend;original_read=backend.read;snapshots=[]
        def observe_read():
            snapshot=original_read()
            snapshots.append(dict(tick=snapshot.tick,player=dict(zip(PLAYER_FIELDS,snapshot.observation['player'].tolist())),
                diagnostics=snapshot.diagnostics))
            return snapshot
        backend.read=observe_read
        try:
            result=worker.env.step(np.int64(action))
            report.update(status='failure_not_reproduced',result_info=result[4])
        except Exception as exc:
            report.update(status='failure_reproduced',error=f'{type(exc).__name__}: {exc}',transition_info=getattr(exc,'transition_info',None))
            probes=[]
            try:
                result=worker.env.step(np.int64(2));probes.append(dict(name='turn_left',info=result[4]))
            except Exception as probe_error:
                probes.append(dict(name='turn_left',error=str(probe_error),info=getattr(probe_error,'transition_info',None)))
            report['control_probes']=probes
            if a.probe_wait:
                wait_started=time.monotonic();wait_rows=[]
                while time.monotonic()-wait_started<30:
                    check();result=worker.env.step(np.int64(0));d=result[4]['diagnostics']
                    wait_rows.append(dict(room=d['room'],action=d['player_action'],success=bool(result[4].get('task_success'))))
                    if result[2] or result[3] or d['room']!=3:break
                report['neutral_wait_probes']=wait_rows
            if a.probe_recovery:
                raw=worker.env.unwrapped;recovery=[]
                def record(name,error=None):
                    snap=backend.read();d=snap.diagnostics
                    recovery.append(dict(name=name,error=error,player=dict(zip(PLAYER_FIELDS,snap.observation['player'].tolist())),
                        action=d.get('player_action'),ui=d.get('ui')))
                    return d
                for name,button in (('confirm',None),('cancel',None),('inventory_toggle','START'),('pause_toggle','BACK')):
                    check();error=None
                    try:
                        if button:
                            before=raw.updates_per_action
                            try:
                                for _ in range(2):
                                    backend.set_extra_buttons((button,));raw.updates_per_action=6;raw.step(np.zeros(9,np.int64))
                                    raw.updates_per_action=2;raw.step(np.zeros(9,np.int64))
                            finally:raw.updates_per_action=before;backend.release()
                        else:worker.env.step(np.int64(4 if name=='confirm' else 6))
                    except Exception as recovery_error:error=str(recovery_error)
                    d=record(name,error)
                    if d.get('ui',{}).get('active') is False:
                        try:
                            result=worker.env.step(np.int64(2));record(name+'_turn_check')
                            report['recovery_succeeded']=True;break
                        except Exception as turn_error:record(name+'_turn_check',str(turn_error))
                report['recovery_probes']=recovery
    finally:
        if 'snapshots' in locals():report['failed_action_snapshots']=snapshots
        worker.close();report.update(wall_seconds=time.monotonic()-began,resources=guard.report(),
            source_unchanged={p:digest(p)==value for p,value in hashes.items()},worker_stopped=not worker.process or worker.process.poll() is not None)
        (output/'result.json').write_text(json.dumps(report,indent=2,default=json_default)+'\n')
        print(json.dumps({k:report.get(k) for k in ('status','known_actions','failed_action','error','wall_seconds')}))


if __name__=='__main__':main()
