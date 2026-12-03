"""Explicit tank and screen-relative modern action contracts."""
import numpy as np

BUTTONS=('cross','square','circle','triangle','l1','r1','l2','r2')
MENU_BUTTONS=('start','select')
TANK_DIRECTIONS=((),('UP',),('DOWN',),('LEFT',),('RIGHT',),('UP','LEFT'),('UP','RIGHT'),('DOWN','LEFT'),('DOWN','RIGHT'))


def validate(action,mode,raw_menu_buttons=False,exclude_raw_pause=False):
    if not isinstance(raw_menu_buttons,bool):raise ValueError('raw_menu_buttons must be boolean')
    if not isinstance(exclude_raw_pause,bool):raise ValueError('exclude_raw_pause must be boolean')
    a=np.asarray(action,dtype=np.float32)
    if mode=='semantic':
        from src.environment.semantic_actions import ACTION_COUNT
        if a.shape!=(1,) or not np.isfinite(a).all() or a[0]!=int(a[0]) or not 0<=a[0]<ACTION_COUNT:
            raise ValueError('Invalid semantic action')
        return a
    n=(9 if mode=='tank' else 10 if mode=='modern' else 0)+((1 if exclude_raw_pause else 2) if raw_menu_buttons else 0)
    if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('Wrong action shape or nonfinite values')
    if mode=='tank':
        if a[0]!=int(a[0]) or not 0<=a[0]<len(TANK_DIRECTIONS):raise ValueError('Invalid tank direction')
        bits=a[1:]
    else:
        if np.max(np.abs(a[:2]))>1:raise ValueError('Modern stick outside [-1,1]')
        bits=a[2:]
    if not np.isin(bits,[0,1]).all():raise ValueError('Buttons must be binary')
    return a


def from_input(row,binding):
    if binding.get('verified') is not True:raise ValueError('Controller binding must be verified explicitly')
    mode=binding['mode'];channels=binding['channels']
    def read(name):
        spec=channels[name];value=row
        for part in spec['path']:value=value[part]
        if not isinstance(value,(int,float,bool)) or not np.isfinite(value):raise ValueError('Invalid controller channel '+name)
        return float(value)*spec.get('scale',1)+spec.get('offset',0)
    menus=binding.get('raw_menu_buttons',False)
    no_pause=binding.get('exclude_raw_pause',False)
    if menus and no_pause and 'select' in channels and read('select')>=channels['select'].get('threshold',.5):
        raise ValueError('Pause input is outside the selected action preset')
    buttons=[float(read(name)>=channels[name].get('threshold',.5)) for name in BUTTONS+((MENU_BUTTONS[:1] if no_pause else MENU_BUTTONS) if menus else ())]
    if mode=='modern':
        stick=np.clip([read('stick_x'),read('stick_y')],-1,1)
        deadzone=binding.get('deadzone',.15)
        if not 0<=deadzone<1:raise ValueError('Invalid deadzone')
        if np.linalg.norm(stick)<deadzone:stick[:]=0
        return validate([*stick,*buttons],mode,menus,no_pause)
    directions=tuple(n.upper() for n in ('up','down','left','right') if read(n)>=channels[n].get('threshold',.5))
    if directions not in TANK_DIRECTIONS:raise ValueError('Conflicting tank directions; preserve raw segment')
    return validate([TANK_DIRECTIONS.index(directions),*buttons],mode,menus,no_pause)


def apply(controller,action,mode,raw_menu_buttons=False,exclude_raw_pause=False):
    a=validate(action,mode,raw_menu_buttons,exclude_raw_pause)
    if mode=='tank' and a[0]<=4 and not raw_menu_buttons:controller.apply(a.astype(np.int64));return
    pad,vg=controller.pad,controller.vg
    pad.reset()
    if mode=='modern':pad.left_joystick_float(x_value_float=float(a[0]),y_value_float=float(-a[1]));bits=a[2:]
    else:
        bits=a[1:]
        for direction in TANK_DIRECTIONS[int(a[0])]:pad.press_button(button=getattr(vg.XUSB_BUTTON,'XUSB_GAMEPAD_DPAD_'+direction))
    for bit,name in zip(bits[:6],('A','X','B','Y','LEFT_SHOULDER','RIGHT_SHOULDER')):
        if bit:pad.press_button(button=getattr(vg.XUSB_BUTTON,'XUSB_GAMEPAD_'+name))
    pad.left_trigger(value=255 if bits[6] else 0);pad.right_trigger(value=255 if bits[7] else 0)
    if raw_menu_buttons:
        for bit,name in zip(bits[8:],('START','BACK')):
            if bit:pad.press_button(button=getattr(vg.XUSB_BUTTON,'XUSB_GAMEPAD_'+name))
    pad.update()
