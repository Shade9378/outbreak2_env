"""Concurrent emulator steps with deterministic per-lane CleanRL bookkeeping."""
from concurrent.futures import ThreadPoolExecutor,wait
import threading
import time
import numpy as np
from tools.cleanrl_runtime import SingleEnvVector


class LaneRuntime:
    def __init__(self,parent,index,lock,abort):
        self.parent=parent;self.index=index;self.lock=lock;self.abort=abort
        self.interactions=parent.interactions;self.pending=[]
        self.transition_discounts=[];self.transition_lambda_powers=[]
    def __getattr__(self,name):return getattr(self.parent,name)
    def check_stop(self):
        if self.abort.is_set():raise RuntimeError('Another parallel worker failed')
        with self.lock:self.parent.check_stop()
    def event(self,row):self.pending.append(('event',dict(row,worker=self.index),self.interactions))
    def episode(self,info,origin):self.pending.append(('episode',(info,origin),self.interactions))
    def flush(self):
        for kind,row,step in self.pending:
            if kind=='event':self.parent.event(row)
            else:self.parent.episode(*row,worker=self.index,end_step=step)
        self.pending.clear()


class ParallelEnvVector:
    def __init__(self,factories,runtime):
        self.runtime=runtime;self.num_envs=len(factories);self.lanes=[];self.closed=False;self.step_seconds=0.
        self.abort=threading.Event();self.lock=threading.Lock()
        self.pool=ThreadPoolExecutor(max_workers=self.num_envs,thread_name_prefix='pcsx-worker')
        try:
            for index,factory in enumerate(factories):
                env=factory();lane=SingleEnvVector(env,LaneRuntime(runtime,index,self.lock,self.abort));self.lanes.append(lane)
                if index and (env.interface!=self.env.interface or env.observation_space!=self.single_observation_space or env.action_space!=self.single_action_space):
                    raise ValueError('Parallel interfaces or spaces differ')
                if not runtime.synthetic and env.interface.get('interaction_clock')!='native_poll_gate_v1':
                    raise ValueError('Parallel live workers require the native frozen input boundary')
                if not index:
                    self.env=env;self.single_observation_space=env.observation_space;self.single_action_space=env.action_space
        except BaseException:
            self.close();raise
    def _map(self,fn):
        futures=[self.pool.submit(fn,index,lane) for index,lane in enumerate(self.lanes)]
        try:return [future.result() for future in futures]
        except BaseException:
            self.abort.set();wait(futures);raise
    def reset(self,seed=None):
        self.runtime.check_stop()
        rows=self._map(lambda i,lane:lane.reset(seed=None if seed is None else seed+i))
        for lane in self.lanes:lane.runtime.flush()
        return np.concatenate([row[0] for row in rows]),dict(worker_info=[row[1] for row in rows])
    def step(self,actions):
        self.runtime.check_stop()
        if len(actions)!=self.num_envs:raise ValueError('One action is required for each worker')
        for index,lane in enumerate(self.lanes):
            lane.runtime.interactions=self.runtime.interactions+index
            lane.runtime.transition_discounts.clear();lane.runtime.transition_lambda_powers.clear()
        started=time.perf_counter()
        try:rows=self._map(lambda i,lane:lane.step(actions[i:i+1]))
        except BaseException:
            for lane in self.lanes:lane.runtime.flush()
            raise
        self.step_seconds+=time.perf_counter()-started
        self.runtime.interactions+=self.num_envs
        self.runtime.transition_discounts.append([lane.runtime.transition_discounts[-1] for lane in self.lanes])
        self.runtime.transition_lambda_powers.append([lane.runtime.transition_lambda_powers[-1] for lane in self.lanes])
        for lane in self.lanes:lane.runtime.flush()
        finals=[row[4].get('final_info',[None])[0] for row in rows]
        extra={}
        if any(info is not None for info in finals):
            extra=dict(final_info=finals,final_observation=[row[4].get('final_observation') for row in rows])
        return (np.concatenate([row[0] for row in rows]),np.concatenate([row[1] for row in rows]),
            np.concatenate([row[2] for row in rows]),np.concatenate([row[3] for row in rows]),extra)
    def close(self):
        if self.closed:return
        self.closed=True;self.abort.set();self.pool.shutdown(wait=True,cancel_futures=True)
        errors=[]
        for lane in self.lanes:
            try:lane.close()
            except BaseException as exc:errors.append(exc)
        if errors:raise RuntimeError('Parallel cleanup failed') from errors[0]
