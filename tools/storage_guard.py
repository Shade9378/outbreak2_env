"""Bound training storage use without deleting user data or changing Windows."""
import ctypes
import os
import math
from pathlib import Path
import shutil
import time

GIB=1024**3


class ResourceLimitError(RuntimeError):
    pass


def windows_memory():
    if os.name!='nt':return None
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[
            (name,ctypes.c_ulonglong) for name in
            ('physical_total','physical_available','commit_limit','commit_available',
             'virtual_total','virtual_available','extended_available')]
    value=Status();value.length=ctypes.sizeof(value)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        raise ctypes.WinError()
    return {name:int(getattr(value,name)) for name in
            ('physical_available','commit_available','commit_limit')}


def process_memory():
    try:
        import psutil
        memory=psutil.Process().memory_info()
        return dict(pid=os.getpid(),private_bytes=getattr(memory,'private',None),rss_bytes=memory.rss)
    except (ImportError,OSError):
        return None


class StorageGuard:
    def __init__(self,output,*,min_output_bytes=2*GIB,min_system_bytes=5*GIB,
                 max_log_bytes=2*GIB,max_commit_growth=None,min_commit_headroom=None,interval=2):
        if max_commit_growth is None:max_commit_growth=float(os.environ.get('PCSX_RL_COMMIT_GROWTH_GIB','.5'))*GIB
        if min_commit_headroom is None:min_commit_headroom=float(os.environ.get('PCSX_RL_COMMIT_HEADROOM_MIB','512'))*1024**2
        if not all(math.isfinite(v) and v>0 for v in (max_commit_growth,min_commit_headroom)):
            raise ValueError('Positive finite memory guard limits required')
        self.output=Path(output).absolute()
        ancestor=self.output
        while not ancestor.exists():
            try:reparse=bool(getattr(ancestor.lstat(),'st_file_attributes',0)&0x400)
            except FileNotFoundError:reparse=False
            if ancestor.is_symlink() or reparse:
                raise ResourceLimitError('Training storage link target is unavailable')
            if ancestor==ancestor.parent:raise ResourceLimitError('Training storage is unavailable')
            ancestor=ancestor.parent
        self.anchor=ancestor
        self.resolved_anchor=ancestor.resolve(strict=True)
        self.system=Path(os.environ.get('SystemDrive','C:')+'\\') if os.name=='nt' else self.resolved_anchor
        self.min_output_bytes=min_output_bytes;self.min_system_bytes=min_system_bytes
        self.max_log_bytes=max_log_bytes;self.max_commit_growth=max_commit_growth
        self.min_commit_headroom=min_commit_headroom
        self.interval=interval;self.checked=None;self.baseline_commit=None
        self.log_bytes=0;self.last_snapshot=None;self.peak_process_private=0

    def check(self,force=False):
        now=time.monotonic()
        if not force and self.checked is not None and now-self.checked<self.interval:return
        try:
            if self.anchor.resolve(strict=True)!=self.resolved_anchor:
                raise ResourceLimitError('Training storage destination changed')
            output_free=shutil.disk_usage(self.resolved_anchor).free
            system_free=shutil.disk_usage(self.system).free
            memory=windows_memory()
        except OSError as exc:
            raise ResourceLimitError(f'Training storage/memory monitor unavailable: {exc}') from exc
        self.checked=now
        process=process_memory()
        if process and process['private_bytes'] is not None:
            self.peak_process_private=max(self.peak_process_private,process['private_bytes'])
        self.last_snapshot=dict(output_free_bytes=output_free,system_free_bytes=system_free,memory=memory,process=process)
        if output_free<self.min_output_bytes or system_free<self.min_system_bytes:
            raise ResourceLimitError(f'Insufficient free disk space reserve: output {output_free} bytes, system {system_free} bytes')
        if memory:
            if self.baseline_commit is None:self.baseline_commit=memory['commit_limit']
            if memory['commit_limit']-self.baseline_commit>self.max_commit_growth:
                raise ResourceLimitError('Windows memory commit limit expanded; stop before further pagefile growth; '
                    f'baseline={self.baseline_commit}, current={memory["commit_limit"]}, allowed_growth={self.max_commit_growth}')
            if memory['physical_available']<256*1024**2 or memory['commit_available']<self.min_commit_headroom:
                raise ResourceLimitError('Windows memory headroom is too low for sustained training; '
                    f'physical_available={memory["physical_available"]}, commit_available={memory["commit_available"]}, '
                    f'required_commit_headroom={self.min_commit_headroom}')

    def account_log(self,text,retained_bytes=None):
        self.log_bytes=self.log_bytes+len(text.encode('utf-8')) if retained_bytes is None else retained_bytes
        if self.log_bytes>=self.max_log_bytes:
            raise ResourceLimitError('Per-run training log budget reached; start a new resumed run after reviewing storage')

    def report(self):
        return dict(min_output_bytes=self.min_output_bytes,min_system_bytes=self.min_system_bytes,
                    max_log_bytes=self.max_log_bytes,max_commit_growth_bytes=self.max_commit_growth,
                    baseline_commit_limit_bytes=self.baseline_commit,
                    commit_limit_growth_bytes=(self.last_snapshot['memory']['commit_limit']-self.baseline_commit
                        if self.baseline_commit is not None and self.last_snapshot and self.last_snapshot['memory'] else None),
                    peak_process_private_bytes=self.peak_process_private,
                    min_commit_headroom_bytes=self.min_commit_headroom,
                    check_interval_seconds=self.interval,logged_bytes=self.log_bytes,last_snapshot=self.last_snapshot)
