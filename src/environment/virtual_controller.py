"""Verify a newly allocated virtual target is identified and neutral."""
import ctypes
import time
from ctypes import wintypes


def attach_virtual_pad(factory, *, sleep=time.sleep):
    for attempt in range(3):
        try:
            return factory()
        except AssertionError as exc:
            if 'could not connect to ViGEmBus' not in str(exc):raise
            if attempt==2:
                raise RuntimeError('Owned virtual controller attachment failed after3 attempts; no device settings changed') from exc
        sleep(.25*(attempt+1))


class Gamepad(ctypes.Structure):
    _fields_=[('buttons',wintypes.WORD),('left_trigger',ctypes.c_ubyte),('right_trigger',ctypes.c_ubyte),
              ('lx',ctypes.c_short),('ly',ctypes.c_short),('rx',ctypes.c_short),('ry',ctypes.c_short)]


class State(ctypes.Structure):
    _fields_=[('packet',wintypes.DWORD),('pad',Gamepad)]


def xinput_reader():
    dll=ctypes.WinDLL('xinput1_4.dll')
    fn=dll.XInputGetState
    fn.argtypes=[wintypes.DWORD,ctypes.POINTER(State)];fn.restype=wintypes.DWORD
    def read(index):
        state=State()
        if fn(index,ctypes.byref(state))!=0:return None
        return {name:int(getattr(state.pad,name)) for name,_ in Gamepad._fields_}
    return read


def target_index(pad):
    from vgamepad.win import vigem_client as api,vigem_commons as constants
    index=wintypes.ULONG()
    code=api.vigem_target_x360_get_user_index(pad._busp,pad._devicep,ctypes.byref(index))
    return index.value if code==constants.VIGEM_ERRORS.VIGEM_ERROR_NONE else None


def ensure_neutral(pad,timeout=2.,*,get_index=None,read=None,clock=time.monotonic,sleep=time.sleep):
    get_index=get_index or target_index;read=read or xinput_reader()
    started=clock();primed=False
    pad.reset();pad.update()
    while clock()-started<timeout:
        index=get_index(pad)
        state=read(index) if index is not None else None
        if state is not None and all(value==0 for value in state.values()):return index
        if not primed and clock()-started>=.25:
            pad.right_joystick(x_value=1,y_value=0);pad.update();sleep(.02)
            pad.reset();pad.update();primed=True
        sleep(.02)
    pad.reset();pad.update()
    raise RuntimeError('Virtual controller did not reach a verified neutral XInput state')
