"""Temporarily disable rendering only in the validated private state-only instance."""
from contextlib import contextmanager
import json
from pathlib import Path
import runpy
import socket
import sys
from tools.prepare_training_instance import read_ini
from tools.train_session import validate_instance_config


@contextmanager
def temporary_null_renderer(manifest):
    config=json.loads(Path(manifest['environment_config']).read_text())
    validate_instance_config(manifest,config)
    with socket.socket() as probe:
        probe.settimeout(.2)
        if probe.connect_ex(('127.0.0.1',manifest['port']))==0:
            raise RuntimeError('Private instance already running; renderer left untouched')
    path=Path(manifest['application_data_path'])/'inis/PCSX2.ini'
    ini=read_ini(path)
    previous=ini['EmuCore/GS'].get('Renderer')
    ini['EmuCore/GS']['Renderer']='11'
    with path.open('w',encoding='utf-8') as stream:ini.write(stream)
    try:
        yield
    finally:
        ini=read_ini(path)
        if previous is None:ini.remove_option('EmuCore/GS','Renderer')
        else:ini['EmuCore/GS']['Renderer']=previous
        with path.open('w',encoding='utf-8') as stream:ini.write(stream)


def main():
    if len(sys.argv)<2:raise SystemExit('Usage: tools.null_renderer MODULE [arguments]')
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    module=sys.argv.pop(1)
    with temporary_null_renderer(manifest):runpy.run_module(module,run_name='__main__')


if __name__=='__main__':main()
