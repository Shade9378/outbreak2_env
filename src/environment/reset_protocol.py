"""Confirm a queued save load by its saved UI clock and subsequent progress."""
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import struct
import time
import zipfile


@lru_cache(maxsize=16)
def saved_ui_clock(path,size,modified):
    from tools.bootstrap_env_config import memory_stream
    with zipfile.ZipFile(path) as archive,ExitStack() as stack:
        info=archive.getinfo('eeMemory.bin')
        if info.file_size!=0x2000000:raise ValueError('Expected 32MiB EE RAM save member')
        stream=memory_stream(archive,path,info,stack)
        stream.read(0x300974);value=stream.read(4)
        if len(value)!=4:raise ValueError('Truncated reset clock in save')
        return struct.unpack('<I',value)[0]


def load_verified(client,reset,fields,*,advance=None,after_load=None):
    from src.environment.pcsx2_backend import Field
    state=Path(reset['state_file']).resolve();stat=state.stat()
    saved=saved_ui_clock(str(state),stat.st_size,stat.st_mtime_ns)
    deadline=time.monotonic()+reset.get('timeout_seconds',10.)
    clock_field=[Field('_reset_ui_tick',0x300974,'u32')]
    def clock():return client.read(clock_field)['_reset_ui_tick']
    before=clock()
    while saved-64<=before<=saved+16:
        if time.monotonic()>=deadline:raise RuntimeError('Reset clock did not separate from saved marker')
        if advance:advance()
        else:time.sleep(.002)
        before=clock()
    client.load_slot(reset['slot'])
    if after_load:after_load()
    restored=previous=None
    while time.monotonic()<deadline:
        current=clock()
        if restored is None:
            if saved<=current<=saved+64 and (current<before if before>saved else current-before>64):
                restored=previous=current
        else:
            if current<previous:raise RuntimeError('Another clock rollback occurred during reset confirmation')
            previous=current
            if current-restored>=4:
                values=client.read(fields)
                okay=all(abs(values[name]-spec['value'])<=spec.get('tolerance',0) for name,spec in reset['expected'].items())
                ending=clock()
                if ending<current:raise RuntimeError('Save load completed after reset anchor capture')
                if okay:return values,dict(protocol='saved_ui_rollback_v1',saved_ui_tick=saved,before_ui_tick=before,
                    restored_ui_tick=restored,ready_ui_tick=ending)
        if advance:advance()
        else:time.sleep(.002)
    raise RuntimeError('Queued save load was not confirmed by saved clock and anchors')
