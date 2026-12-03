"""Bounded one/two/four-emulator collection benchmark without PPO training."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
import numpy as np
import psutil
from tools.cleanrl_env import make_factory
from tools.prepare_training_instance import read_ini
from tools.storage_guard import StorageGuard,windows_memory,GIB
from tools.train_session import configure_speed,start_instance,stop_instance
from src.environment.parallel_instance import VERSION,BASE_PORT
from src.environment.pcsx2_backend import Field

PROJECT=Path(__file__).resolve().parents[1]
STOP=PROJECT/'STOP_PARALLEL_BENCHMARK'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clone_instance(template,config,root,index):
    root=root.resolve()
    if root.exists():raise ValueError('Worker directory already exists')
    application=root/'PCSX2'
    source=Path(template['application_data_path'])
    folders={'Bios':'bios','Savestates':'sstates','MemoryCards':'memcards','Logs':'logs',
        'Cache':'cache','InputProfiles':'inputprofiles','Snapshots':'snaps','Videos':'videos',
        'Cheats':'cheats','Patches':'patches','UserResources':'resources','Textures':'textures'}
    for folder in set(folders.values())|{'inis','gamesettings'}:(application/folder).mkdir(parents=True,exist_ok=True)
    ini=read_ini(source/'inis/PCSX2.ini')
    for folder in ('bios','memcards','inputprofiles','gamesettings'):
        for item in (source/folder).iterdir():
            if item.is_file():shutil.copy2(item,application/folder/item.name)
    state=Path(config['reset']['state_file'])
    shutil.copy2(state,application/'sstates'/state.name)
    for key,folder in folders.items():ini['Folders'][key]=str(application/folder)
    ini['EmuCore']['PINESlot']=str(BASE_PORT+index)
    ini['EmuCore']['SaveStateOnShutdown']='false'
    ini['UI']['PauseOnFocusLoss']='false'
    with (application/'inis/PCSX2.ini').open('w',encoding='utf-8') as stream:ini.write(stream)
    worker=dict(version=VERSION,index=index,root=str(root))
    cfg=copy.deepcopy(config);cfg.pop('owned_process',None)
    cfg.update(port=BASE_PORT+index,parallel_worker=worker,controls_verified=True)
    cfg['local_pad']=dict(name='Local\\PCSX_RL_'+uuid.uuid4().hex,consumer_pid=0)
    cfg['input_guard']=dict(settings_file=str(application/'inis/PCSX2.ini'),xinput_index=0)
    cfg['reset']['state_file']=str(application/'sstates'/state.name)
    cfg['reset']['state_sha256']=digest(state)
    manifest=dict(template,data_path=str(root),application_data_path=str(application),
        environment_config=str(root/'environment.local.json'),port=BASE_PORT+index,parallel_worker=worker)
    (root/'environment.local.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (root/'instance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


class Worker:
    def __init__(self,manifest):
        self.manifest=manifest;self.process=None;self.env=None
    def boot(self,speed,stop):
        self.process=start_instance(self.manifest,unlimited=configure_speed(self.manifest,speed))
        psutil.Process(self.process.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        cfg=json.loads(Path(self.manifest['environment_config']).read_text())
        self.env=make_factory(cfg,action_set='semantic',encoder='legacy',stop_requested=stop)()
        self.env.reset()
    def state(self):
        return self.env.unwrapped.backend.client.read([
            Field('a',0x4C5E48,'f32'),Field('b',0x4C5E50,'f32'),Field('heading',0x4C5EA2,'i16'),
            Field('tick',0x830D08,'f32'),Field('ui',0x300974,'u32'),Field('room',0x30095C,'u16')])
    def close(self):
        try:
            if self.env:self.env.close()
        finally:
            if self.process:stop_instance(self.process)


def record(result):
    obs,reward,term,trunc,info=result
    if term or trunc:raise RuntimeError('Fixed movement sequence unexpectedly ended an episode')
    if info['diagnostics']['player_health']!=2000:raise RuntimeError('Benchmark health changed')
    return dict(observation=obs.tolist(),reward=float(reward),
        elapsed_updates=info['total_elapsed_updates'],room=info['diagnostics']['room'])


def compare(reference,rows):
    if len(reference)!=len(rows):return False
    return all(a==b for a,b in zip(reference,rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,nargs='+',default=[1,2,4])
    parser.add_argument('--steps',type=int,default=80);parser.add_argument('--trials',type=int,default=2)
    parser.add_argument('--speed',type=float,default=100)
    parser.add_argument('--max-seconds',type=float,default=900)
    a=parser.parse_args()
    if a.workers[0]!=1 or len(set(a.workers))!=len(a.workers) or any(n not in (1,2,4) for n in a.workers):
        parser.error('Use unique worker counts from 1,2,4 with one-worker reference first')
    if not 16<=a.steps<=256 or not 1<=a.trials<=3:parser.error('Require 16..256 decisions and 1..3 trials')
    output=a.output.resolve()
    if not output.is_relative_to((PROJECT/'derived/verification').resolve()):raise ValueError('Use verification output storage')
    if output.exists():raise ValueError('Benchmark output already exists')
    guard=StorageGuard(output);guard.check(force=True);output.mkdir(parents=True)
    template=json.loads((PROJECT/'derived/training/emulator/instance.json').read_text())
    cfg=json.loads((PROJECT/'derived/training/notebook_bearing_continued_20261130/pickup_05/training/run_config.json').read_text())['environment']
    cfg=copy.deepcopy(cfg);cfg.update(lean_navigation=True,native_batch=True)
    protected=[template['source_save'],template['source_settings'],template['environment_config'],
        str(Path(template['application_data_path'])/'inis/PCSX2.ini'),
        str(PROJECT/'src/environment/notebook_gate.py'),str(PROJECT/'src/environment/learning_objective.py'),
        str(PROJECT/'data/tasks/notebook_pickup.json')]
    protected.extend(template.get('source_card_hashes',{}))
    hashes={p:digest(p) for p in protected}
    source=json.loads((PROJECT/'derived/verification/lean_sampler_final_benchmark_20261129/reference_1x/evaluation.json').read_text())
    actions=(source['fixed_actions']*((a.steps+len(source['fixed_actions'])-1)//len(source['fixed_actions'])))[:a.steps]
    if any(x not in (0,1,2,3) for x in actions):raise ValueError('Use only the verified free-movement sequence')
    started=time.monotonic();active=[];spawned=[];failure=[];finished=threading.Event();samples=[];lock=threading.Lock()
    report=dict(status='running',training=False,requested_speed=a.speed,steps=a.steps,trials=a.trials,
        architecture='One Python coordinator with concurrent private native emulator steps; no learner',
        logical_cpus=os.cpu_count(),profiles=[],priority='below_normal',actions=actions)
    manifests=[];reference=None
    def persist():(output/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
    def check():
        with lock:guard.check(force=True)
        memory=windows_memory()
        if memory and memory['physical_available']<4*GIB:raise RuntimeError('Four-GiB physical memory reserve reached')
        if STOP.exists():raise KeyboardInterrupt()
        if time.monotonic()-started>a.max_seconds:raise TimeoutError('Whole benchmark wall budget')
        if failure:raise RuntimeError(failure[0])
    def watch():
        while not finished.wait(1):
            try:
                check();private=psutil.Process().memory_info().private;cpus=0.
                for w in list(active):
                    if w.process and w.process.poll() is None:
                        proc=psutil.Process(w.process.pid);private+=proc.memory_info().private
                        times=proc.cpu_times();cpus+=times.user+times.system
                samples.append(dict(wall_seconds=time.monotonic()-started,private_bytes=private,
                    emulator_cpu_seconds=cpus,memory=windows_memory()))
            except BaseException as exc:failure.append(type(exc).__name__+': '+str(exc));return
    monitor=threading.Thread(target=watch,daemon=True);monitor.start()
    try:
        for index in range(max(a.workers)):
            manifests.append(clone_instance(template,cfg,output/f'worker_{index}',index))
        report['identities']=[dict(port=m['port'],directory=m['data_path'],
            channel=json.loads(Path(m['environment_config']).read_text())['local_pad']['name']) for m in manifests]
        for count in a.workers:
            check()
            for m in manifests[:count]:
                memory=windows_memory()
                if memory and memory['physical_available']<6*GIB:
                    report['stopped_before_workers']=count;report['stop_reason']='Six-GiB prelaunch memory reserve';break
                w=Worker(m);active.append(w);spawned.append(w);w.boot(a.speed,lambda:STOP.exists() or bool(failure));check()
            if len(active)!=count:break
            with ThreadPoolExecutor(max_workers=count) as pool:
                isolation=[]
                for index,w in enumerate(active):
                    before=[x.state() for x in active]
                    w.env.step(np.int64(2));after=[x.state() for x in active]
                    if before[index]['heading']==after[index]['heading'] or any(before[j]!=after[j] for j in range(count) if j!=index):
                        raise RuntimeError('Cross-worker input isolation failed')
                    held=[x.state() for x in active];w.env.reset();restored=[x.state() for x in active]
                    if any(held[j]!=restored[j] for j in range(count) if j!=index):raise RuntimeError('Cross-worker reset isolation failed')
                    isolation.append(dict(worker=index,input_isolated=True,reset_isolated=True))
                list(pool.map(lambda w:w.env.reset(),active))
                for action in actions[:16]:list(pool.map(lambda w:w.env.step(np.int64(action)),active))
                trials=[]
                for trial in range(a.trials):
                    list(pool.map(lambda w:w.env.reset(),active));check()
                    traces=[[] for _ in active];cpu_before=sum(sum(psutil.Process(w.process.pid).cpu_times()[:2]) for w in active)
                    began=time.perf_counter()
                    for action in actions:
                        check()
                        results=list(pool.map(lambda w:w.env.step(np.int64(action)),active))
                        for index,result in enumerate(results):traces[index].append(record(result))
                    elapsed=time.perf_counter()-began
                    cpu_after=sum(sum(psutil.Process(w.process.pid).cpu_times()[:2]) for w in active)
                    if reference is None:reference=traces[0]
                    exact=[compare(reference,rows) for rows in traces]
                    if not all(exact):raise RuntimeError('Worker trajectory differs from one-worker reference')
                    updates=sum(sum(row['elapsed_updates'] for row in rows) for rows in traces)
                    row=dict(trial=trial,decisions=count*a.steps,wall_seconds=elapsed,
                        decisions_per_second=count*a.steps/elapsed,aggregate_real_time=updates/30/elapsed,
                        observed_updates=updates,exact=exact,emulator_cpu_cores=(cpu_after-cpu_before)/elapsed)
                    trials.append(row)
                    (output/f'trace_{count}_{trial}.json').write_text(json.dumps(traces)+'\n')
                    print(json.dumps(dict(workers=count,**row)),flush=True)
                total=sum(r['wall_seconds'] for r in trials)
                report['profiles'].append(dict(workers=count,isolation=isolation,trials=trials,
                    decisions_per_second=count*a.steps*a.trials/total))
                persist()
            for w in active:w.close()
            active.clear()
        report['status']='complete' if len(report['profiles'])==len(a.workers) else 'resource_limited'
    except BaseException as exc:
        report.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
    finally:
        finished.set();monitor.join(timeout=3)
        cleanup=[]
        for w in active:
            try:w.close();cleanup.append(True)
            except Exception as exc:cleanup.append(str(exc))
        report.update(wall_seconds=time.monotonic()-started,cleanup=cleanup,resources=guard.report(),
            source_unchanged={p:digest(p)==h for p,h in hashes.items()},stop_policy_retained=(PROJECT/'STOP_POLICY').exists())
        report['peak_aggregate_private_bytes']=max((s['private_bytes'] for s in samples),default=None)
        (output/'resources.json').write_text(json.dumps(samples,indent=2)+'\n')
        report['owned_processes']=[dict(pid=w.process.pid,exit_code=w.process.poll()) for w in spawned if w.process]
        report['all_workers_stopped']=all(w.process is None or w.process.poll() is not None for w in spawned) and all(not any(c.status==psutil.CONN_LISTEN and c.laddr.port==m['port'] for c in psutil.net_connections(kind='tcp')) for m in manifests)
        persist()
    if not all(report['source_unchanged'].values()) or not report['all_workers_stopped']:raise RuntimeError('Source or cleanup check failed')


if __name__=='__main__':main()
