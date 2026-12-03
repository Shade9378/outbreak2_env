import configparser


def validate_input_guard(config,index):
    guard=config.get('input_guard')
    if not guard:return
    if index!=guard['xinput_index']:raise RuntimeError('Owned virtual controller index differs from isolated emulator bindings')
    ini=configparser.ConfigParser(interpolation=None,strict=False);ini.optionxform=str
    if not ini.read(guard['settings_file'],encoding='utf-8-sig'):raise RuntimeError('Isolated emulator settings are missing')
    if ini.get('InputSources','XInput',fallback='false')!='true' or ini.get('Pad1','Type',fallback='None')!='DualShock2':
        raise RuntimeError('Isolated emulator virtual pad is disabled')
    if ini.get('InputSources','SDL',fallback='true')!='false' or ini.get('InputSources','DInput',fallback='true')!='false':
        raise RuntimeError('Isolated emulator must not consume physical SDL/DirectInput controllers')
    expected={'Up':'DPadUp','Down':'DPadDown','Left':'DPadLeft','Right':'DPadRight',
              'Cross':'A','Circle':'B','Square':'X','Triangle':'Y','L1':'LeftShoulder','R1':'RightShoulder',
              'L2':'+LeftTrigger','R2':'+RightTrigger','Start':'Start','Select':'Back',
              'LUp':'-LeftY','LDown':'+LeftY','LLeft':'-LeftX','LRight':'+LeftX'}
    for button,channel in expected.items():
        if ini.get('Pad1',button,fallback='')!=f'XInput-{index}/{channel}':raise RuntimeError(f'Isolated binding mismatch: {button}')
